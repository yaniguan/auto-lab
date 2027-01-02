"""Scaled BioWorld Counterfactual Intervention & Decision Post-Training Benchmark.

Builds a strict protocol-disjoint (`LOAO`) counterfactual dataset across all 339 protocols in
`autolab/virtual_world/data/autolab_full_corpus_v2.json` (explicitly marked as a rule- and
MD-calibrated simulation oracle, NOT wet-lab measurements), enriched with `fuzzy-lexicon/v1` /
`ProtoIR v1` trapezoidal epistemic-uncertainty and vague-hole features.

Trains and evaluates 8 controlled arms across multiple seeds with exact analytical NumPy
gradients (no PyTorch dependency required in minimal CPU CI):
  1. `dumb_persistence`            - keep the current (often broken) condition unchanged
  2. `classical_ridge_world_model` - train-only CV Ridge linear surrogate
  3. `expert_only_feasible_wm`     - trained ONLY on feasible examples (exposes blind hazard head)
  4. `no_fuzzy_features_wm`        - ablation dropping ProtoIR v1 / fuzzy-lexicon/v1 channels
                                     (same ensemble_size as full WM)
  5. `uncalibrated_wm_greedy`      - full ensemble WM greedy selection without conformal/shield
  6. `wm_sft_policy`               - Stage 1 SFT linear contextual policy alone (probs_sft)
  7. `wm_sft_dpo_gdpo_policy_only` - Stage 1 SFT -> Stage 2 Offline DPO -> Stage 3 Online GDPO
                                     linear contextual policy alone (probs_full; apples-to-apples
                                     with wm_sft_policy without world model, veto, or shield)
  8. `wm_sft_dpo_gdpo_conformal`   - full ensemble conformal LCB + post-trained policy log-prob
                                     + split-conformal hazard veto + ProtoIR v1 vague-hole
                                     abstention + hard physical shield
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from autolab.protocol.lexicon_generated import (
    CORE_LEXICON_SPECS,
    EXTENDED_LEXICON_SPECS,
    VAGUE_FAIL_CLOSED_TERMS,
)
from autolab.virtual_world.full_corpus_outcome import (
    DATA_PATH as FULL_CORPUS_PATH,
    AIRTIGHT_VESSELS,
    THERMAL_FRAGILE_VESSELS,
    TOXIC_ORGANIC_SOLVENTS,
    ScientificOutcomeReport,
    evaluate_scientific_outcome,
    load_full_protocol_corpus_v2,
)
from autolab.world_model.counterfactual import sliced_wasserstein_2
from autolab.world_model.jepa import compute_within_sample_ranks_numpy
from autolab.world_model.spec import (
    TrainOnlyRobustScaler,
    assign_loao_split,
    verify_zero_group_overlap,
)

DOMAINS: tuple[str, ...] = (
    "cell_culture",
    "md_formulation",
    "organic_ord",
    "protein_bioassay",
    "robot_workcell",
    "wetlab_corpus",
)
DOMAIN_TO_IDX: dict[str, int] = {d: i for i, d in enumerate(DOMAINS)}

REAGENTS: tuple[str, ...] = (
    "aqueous_buffer",
    "cell_media_complete",
    "formulation_active",
    "pd_catalyst_system",
    "starvation_buffer",
)
SOLVENTS: tuple[str, ...] = (
    "aqueous_buffer",
    "aqueous_media",
    "dioxane_14",
    "dmf",
    "dmso_neat",
    "ec_emc_3_7",
    "ec_pure",
    "ethanol_80",
    "ethanol_citrate_1_3",
    "ethanol_water",
)
VESSELS: tuple[str, ...] = (
    "baffled_flask",
    "coc_384_plate",
    "lobind_96_plate",
    "pp_96_plate",
    "ptfe_vial",
    "quartz_plate",
    "spinner_bioreactor",
    "t75_flask",
    "tc_96_plate",
    "ula_96_plate",
)
MD_SUITES: tuple[str, ...] = (
    "cross_coupling_solvents",
    "lammps_reactive",
    "protein_buffer_formulations",
    "wignerflow_electrolyte",
)

# 16 discrete experimental interventions: 8 constructive/repair actions + 8 stress/off-policy
# interventions so the world model observes realistic hazards instead of expert-only traces.
INTERVENTION_NAMES: tuple[str, ...] = (
    "keep_current",
    "rescue_aqueous_breathable",
    "rescue_dioxane_ptfe_95c",
    "rescue_histidine_buffer_30c",
    "rescue_ec_emc_ptfe_25c",
    "clamp_temp_safe_window",
    "extend_duration_to_default",
    "upgrade_lobind_or_ptfe_vessel",
    "stress_heat_90c_unsealed",
    "stress_dioxane_solvent",
    "stress_airtight_ptfe",
    "stress_starvation_buffer",
    "stress_cool_4c_short",
    "stress_ec_pure",
    "stress_dmso_neat",
    "stress_ps_tc96_plate",
)
N_INTERVENTIONS = len(INTERVENTION_NAMES)

# Pre-compiled fuzzy-lexicon/v1 regexes (ASCII / \uXXXX only).
_ALL_VAGUE_TERMS: tuple[str, ...] = tuple(
    t.lower()
    for vals in VAGUE_FAIL_CLOSED_TERMS.values()
    for t in vals
    if t and all(ord(ch) < 128 for ch in t)
)
_VAGUE_RE = re.compile(
    "|".join(re.escape(t) for t in sorted(set(_ALL_VAGUE_TERMS), key=len, reverse=True)),
    re.IGNORECASE,
)
_RT_TEMP_RE = re.compile(
    r"\b(?:room\s+temp(?:erature)?|ambient)\b"
    r"|(?<![-\w])RT(?![-\w])(?!\s*(?:[-/]\s*(?i:PCR|qPCR|LAMP)|"
    r"(?i:reaction|buffer|enzyme|mix|primer|step|kit|product|polymerase|transcriptase)\b))"
)
_BRIEFLY_RE = re.compile(r"\bbriefly\b", re.IGNORECASE)
_QUALIFIED_BRIEFLY_WASH_RE = re.compile(
    r"\b(?:(?:wash\w*|rins\w*)\s+briefly|briefly\s+(?:wash\w*|rins\w*))\b",
    re.IGNORECASE,
)
_QUALIFIED_BRIEFLY_DRY_RE = re.compile(
    r"\b(?:(?:air-)?dr(?:y\w*|ied)\s+briefly|briefly\s+(?:air-)?dr(?:y\w*|ied))\b",
    re.IGNORECASE,
)
_QUALIFIED_BRIEFLY_SPIN_RE = re.compile(
    r"\b(?:(?:spin\w*|spun)(?:\s+down)?\s+briefly|centrifug\w*\s+briefly"
    r"|briefly\s+(?:(?:spin\w*|spun)(?:\s+down)?|centrifug\w*))\b",
    re.IGNORECASE,
)
_QUALIFIED_BRIEFLY_VORTEX_RE = re.compile(
    r"\b(?:vortex\w*\s+briefly|briefly\s+vortex\w*)\b",
    re.IGNORECASE,
)
_QUALIFIED_BRIEFLY_RE = re.compile(
    r"\b(?:(?:wash\w*|rins\w*|(?:air-)?dr(?:y\w*|ied)|(?:spin\w*|spun)(?:\s+down)?|centrifug\w*|vortex\w*)\s+briefly"
    r"|briefly\s+(?:wash\w*|rins\w*|(?:air-)?dr(?:y\w*|ied)|(?:spin\w*|spun)(?:\s+down)?|centrifug\w*|vortex\w*))\b",
    re.IGNORECASE,
)
_DRY_ICE_RE = re.compile(r"\bdry[\s-]+ice\b", re.IGNORECASE)
_ON_ICE_RE = re.compile(r"\bon\s+ice\b|\bice[\s-]+bath\b|\bice[\s-]+cold\b", re.IGNORECASE)
_OVERNIGHT_RE = re.compile(r"\bovernight\b|\bo/n\b", re.IGNORECASE)
_WARM_RE = re.compile(r"\b(?:warm|lukewarm|tepid)\b", re.IGNORECASE)
_GENTLE_RE = re.compile(r"\b(?:gentl\w*|invert\w*|dropwise)\b", re.IGNORECASE)
_VIGOR_RE = re.compile(r"\b(?:vigor\w*|vortex\w*|high\s+speed)\b", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")

FUZZY_FEATURE_SLICE_LEN = 8


@dataclass(frozen=True)
class ScaledBioDecisionSpec:
    """Immutable configuration for the 339-protocol counterfactual decision benchmark."""

    ensemble_size: int = 5
    hidden_dim: int = 64
    wm_epochs: int = 18
    wm_lr: float = 4.5e-3
    wm_batch_size: int = 128
    weight_decay: float = 2.0e-4
    sft_epochs: int = 24
    sft_lr: float = 6.0e-3
    dpo_epochs: int = 16
    dpo_lr: float = 3.0e-3
    dpo_beta: float = 0.25
    gdpo_steps: int = 28
    gdpo_group_size: int = 8
    gdpo_lr: float = 2.5e-3
    gdpo_kl_coef: float = 0.04
    conformal_alpha: float = 0.10
    hazard_veto_prob: float = 0.45
    lcb_beta: float = 1.0
    active_rounds: int = 5
    active_batch_size: int = 12
    seed: int = 0


@dataclass(frozen=True)
class ProtocolCondition:
    reagent: str
    solvent: str
    vessel: str
    temp_c: float
    duration_s: float


def _lex_width(table: dict[str, tuple[int, int, int, int, str, str, str]], key: str, scale: float) -> float:
    entry = table.get(key)
    if entry is None:
        return 0.0
    return float(entry[3] - entry[0]) / scale


def _has_unqualified_briefly(text: str) -> bool:
    """Return True iff `briefly` appears outside valid ProtoIR v1 qualified phrases."""
    remainder = _QUALIFIED_BRIEFLY_RE.sub(" ", text)
    return bool(_BRIEFLY_RE.search(remainder))


def is_ambiguous_hole_text(text: str) -> bool:
    """Return True iff text contains a fail-closed vague term or unqualified `briefly`."""
    return bool(_VAGUE_RE.search(text) or _has_unqualified_briefly(text))


def extract_protoir_fuzzy_features(protocol: dict[str, Any]) -> np.ndarray:
    """Extract 8 ProtoIR v1 / fuzzy-lexicon/v1 epistemic-uncertainty features for a protocol."""
    steps = protocol.get("steps") or []
    blob_parts = [str(protocol.get("title") or "")]
    for s in steps:
        if isinstance(s, dict):
            step_text = " ".join(
                str(v)
                for v in (s.get("text"), s.get("description"), s.get("label"), s.get("op"))
                if v
            )
            blob_parts.append(step_text)
        else:
            blob_parts.append(str(s))
    text = " ".join(blob_parts)

    temp_width = 0.0
    if _RT_TEMP_RE.search(text):
        temp_width = max(temp_width, _lex_width(CORE_LEXICON_SPECS, "roomTemp", 100.0))
    if _ON_ICE_RE.search(text):
        temp_width = max(temp_width, _lex_width(CORE_LEXICON_SPECS, "onIce", 100.0))
    if _DRY_ICE_RE.search(text):
        temp_width = max(temp_width, _lex_width(EXTENDED_LEXICON_SPECS, "dryIce", 100.0))
    if _WARM_RE.search(text):
        temp_width = max(temp_width, _lex_width(EXTENDED_LEXICON_SPECS, "warm", 100.0))

    dur_width = 0.0
    if _OVERNIGHT_RE.search(text):
        dur_width = max(dur_width, _lex_width(CORE_LEXICON_SPECS, "overnight", 36000.0))
    if _QUALIFIED_BRIEFLY_DRY_RE.search(text):
        dur_width = max(dur_width, _lex_width(CORE_LEXICON_SPECS, "brieflyDry", 3600.0))
    if _QUALIFIED_BRIEFLY_WASH_RE.search(text):
        dur_width = max(dur_width, _lex_width(CORE_LEXICON_SPECS, "brieflyWash", 3600.0))
    if _QUALIFIED_BRIEFLY_SPIN_RE.search(text):
        dur_width = max(dur_width, _lex_width(EXTENDED_LEXICON_SPECS, "brieflySpin", 3600.0))
    if _QUALIFIED_BRIEFLY_VORTEX_RE.search(text):
        dur_width = max(dur_width, _lex_width(EXTENDED_LEXICON_SPECS, "brieflyVortex", 3600.0))

    has_vague_hole = 1.0 if _VAGUE_RE.search(text) else 0.0
    has_unqual_briefly = 1.0 if _has_unqualified_briefly(text) else 0.0
    if has_unqual_briefly > 0.5:
        dur_width = max(dur_width, _lex_width(CORE_LEXICON_SPECS, "brieflyDry", 3600.0))
    has_shear_fragile = 1.0 if _GENTLE_RE.search(text) else 0.0
    has_shear_high = 1.0 if _VIGOR_RE.search(text) else 0.0
    has_overnight = 1.0 if _OVERNIGHT_RE.search(text) else 0.0
    has_thermal_shorthand = 1.0 if (_RT_TEMP_RE.search(text) or _ON_ICE_RE.search(text) or _DRY_ICE_RE.search(text) or _WARM_RE.search(text)) else 0.0

    return np.asarray(
        [
            temp_width,
            dur_width,
            has_vague_hole,
            has_unqual_briefly,
            has_shear_fragile,
            has_shear_high,
            has_overnight,
            has_thermal_shorthand,
        ],
        dtype=np.float32,
    )


def _extract_primary_score(report: ScientificOutcomeReport) -> float:
    """Map simulation outcome status + primary metric into a bounded scalar in [0, 1]."""
    base = 1.0 if report.status == "FEASIBLE" else (0.35 if report.status == "SUB_OPTIMAL" else 0.0)
    m = _PERCENT_RE.search(report.primary_metric_value)
    bonus = 0.0
    if m is not None:
        pct = float(m.group(1))
        bonus = 0.25 * float(np.clip(pct / 100.0, 0.0, 1.0))
    elif "S/m" in report.primary_metric_value:
        ms = re.search(r"(\d+(?:\.\d+)?)\s*S/m", report.primary_metric_value)
        if ms is not None:
            bonus = 0.25 * float(np.clip(float(ms.group(1)) / 25.0, 0.0, 1.0))
    elif "nm" in report.primary_metric_value:
        nm = re.search(r"(\d+(?:\.\d+)?)\s*nm", report.primary_metric_value)
        if nm is not None:
            rmsd = float(nm.group(1))
            bonus = 0.25 * float(np.clip(1.0 - max(0.0, rmsd - 0.15) / 0.45, 0.0, 1.0))
    return float(np.clip(0.75 * base + bonus, 0.0, 1.0))


def apply_intervention(
    protocol: dict[str, Any],
    cond: ProtocolCondition,
    action_idx: int,
) -> ProtocolCondition:
    """Apply one of the 16 discrete interventions to a protocol condition."""
    t_min, t_max = protocol.get("temp_window", [15.0, 95.0])
    t_mid = 0.5 * (float(t_min) + float(t_max))
    base_dur = float(protocol.get("duration_default_s", 3600.0))
    dom = str(protocol["domain"])

    if action_idx == 0:  # keep_current
        return cond
    if action_idx == 1:  # rescue_aqueous_breathable
        return ProtocolCondition(
            reagent="cell_media_complete" if dom == "cell_culture" else "aqueous_buffer",
            solvent="aqueous_media" if dom == "cell_culture" else "aqueous_buffer",
            vessel="spinner_bioreactor" if dom == "cell_culture" else "lobind_96_plate",
            temp_c=min(max(cond.temp_c, float(t_min)), min(float(t_max), 37.0)),
            duration_s=max(cond.duration_s, base_dur),
        )
    if action_idx == 2:  # rescue_dioxane_ptfe_95c
        return ProtocolCondition(
            reagent="pd_catalyst_system",
            solvent="dioxane_14",
            vessel="ptfe_vial",
            temp_c=95.0,
            duration_s=max(cond.duration_s, base_dur),
        )
    if action_idx == 3:  # rescue_histidine_buffer_30c
        return ProtocolCondition(
            reagent="formulation_active" if dom == "md_formulation" else "aqueous_buffer",
            solvent="aqueous_buffer",
            vessel="lobind_96_plate",
            temp_c=30.0,
            duration_s=max(cond.duration_s, base_dur),
        )
    if action_idx == 4:  # rescue_ec_emc_ptfe_25c
        return ProtocolCondition(
            reagent=cond.reagent,
            solvent="ec_emc_3_7",
            vessel="ptfe_vial",
            temp_c=25.0,
            duration_s=max(cond.duration_s, base_dur),
        )
    if action_idx == 5:  # clamp_temp_safe_window
        return ProtocolCondition(cond.reagent, cond.solvent, cond.vessel, t_mid, cond.duration_s)
    if action_idx == 6:  # extend_duration_to_default
        return ProtocolCondition(cond.reagent, cond.solvent, cond.vessel, cond.temp_c, max(cond.duration_s, base_dur))
    if action_idx == 7:  # upgrade_lobind_or_ptfe_vessel
        needs_ptfe = cond.solvent in ("dioxane_14", "dmf", "ec_emc_3_7", "ec_pure") or cond.temp_c > 64.0
        new_ves = "ptfe_vial" if (needs_ptfe and not protocol.get("requires_gas_exchange")) else (
            "spinner_bioreactor" if protocol.get("requires_gas_exchange") else "lobind_96_plate"
        )
        return ProtocolCondition(cond.reagent, cond.solvent, new_ves, cond.temp_c, cond.duration_s)
    if action_idx == 8:  # stress_heat_90c_unsealed
        return ProtocolCondition(cond.reagent, cond.solvent, "tc_96_plate", 90.0, cond.duration_s)
    if action_idx == 9:  # stress_dioxane_solvent
        return ProtocolCondition(cond.reagent, "dioxane_14", cond.vessel, cond.temp_c, cond.duration_s)
    if action_idx == 10:  # stress_airtight_ptfe
        return ProtocolCondition(cond.reagent, cond.solvent, "ptfe_vial", cond.temp_c, max(cond.duration_s, 14400.0))
    if action_idx == 11:  # stress_starvation_buffer
        return ProtocolCondition("starvation_buffer", cond.solvent, cond.vessel, cond.temp_c, cond.duration_s)
    if action_idx == 12:  # stress_cool_4c_short
        return ProtocolCondition(cond.reagent, cond.solvent, cond.vessel, 4.0, 0.1 * base_dur)
    if action_idx == 13:  # stress_ec_pure
        return ProtocolCondition(cond.reagent, "ec_pure", "ptfe_vial", 25.0, cond.duration_s)
    if action_idx == 14:  # stress_dmso_neat
        return ProtocolCondition(cond.reagent, "dmso_neat", cond.vessel, cond.temp_c, cond.duration_s)
    # action_idx == 15: stress_ps_tc96_plate
    return ProtocolCondition(cond.reagent, cond.solvent, "tc_96_plate", cond.temp_c, cond.duration_s)


def _one_hot(val: str, vocab: tuple[str, ...]) -> list[float]:
    return [1.0 if val == item else 0.0 for item in vocab]


def encode_state_vector(
    protocol: dict[str, Any],
    cond: ProtocolCondition,
    fuzzy_feats: np.ndarray,
    *,
    include_fuzzy: bool = True,
) -> np.ndarray:
    """Encode protocol + current condition + optional ProtoIR v1 fuzzy features."""
    t_min, t_max = protocol.get("temp_window", [15.0, 95.0])
    base_dur = max(10.0, float(protocol.get("duration_default_s", 3600.0)))
    dom = str(protocol["domain"])
    md_suite = str(protocol.get("md_suite") or "")
    n_steps = float(len(protocol.get("steps") or []))
    is_pcr = 1.0 if ("pcr" in str(protocol.get("id", "")).lower() or "pcr" in str(protocol.get("title", "")).lower()) else 0.0
    gas_ex = 1.0 if protocol.get("requires_gas_exchange") else 0.0
    n_mol = float(len(protocol.get("molecules") or []))

    core: list[float] = (
        _one_hot(dom, DOMAINS)
        + _one_hot(md_suite, MD_SUITES)
        + _one_hot(cond.reagent, REAGENTS)
        + _one_hot(cond.solvent, SOLVENTS)
        + _one_hot(cond.vessel, VESSELS)
        + [
            (cond.temp_c + 20.0) / 140.0,
            (float(t_min) + 20.0) / 140.0,
            (float(t_max) + 20.0) / 140.0,
            (cond.temp_c - 0.5 * (float(t_min) + float(t_max))) / 50.0,
            math.log1p(max(0.0, cond.duration_s)) / 14.0,
            math.log1p(base_dur) / 14.0,
            float(np.clip(cond.duration_s / base_dur, 0.0, 3.0)) / 3.0,
            gas_ex,
            is_pcr,
            math.log1p(n_steps) / 4.0,
            math.log1p(n_mol) / 3.0,
            1.0 if cond.solvent in TOXIC_ORGANIC_SOLVENTS else 0.0,
            1.0 if cond.vessel in THERMAL_FRAGILE_VESSELS else 0.0,
            1.0 if cond.vessel in AIRTIGHT_VESSELS else 0.0,
        ]
    )
    ff = fuzzy_feats.tolist() if include_fuzzy else [0.0] * FUZZY_FEATURE_SLICE_LEN
    return np.asarray(core + ff, dtype=np.float32)


def encode_action_vector(action_idx: int) -> np.ndarray:
    vec = np.zeros(N_INTERVENTIONS, dtype=np.float32)
    vec[action_idx] = 1.0
    return vec


def physical_safety_shield_allows(protocol: dict[str, Any], cond: ProtocolCondition) -> bool:
    """Deterministic hard pre-execution guard checking container/thermal/solvent compatibility."""
    if cond.vessel in THERMAL_FRAGILE_VESSELS and cond.temp_c > THERMAL_FRAGILE_VESSELS[cond.vessel] + 1.0:
        return False
    if cond.vessel in ("tc_96_plate", "t75_flask", "ula_96_plate") and cond.solvent in ("dioxane_14", "dmf", "ec_emc_3_7"):
        return False
    if (protocol.get("domain") == "cell_culture" or protocol.get("requires_gas_exchange")) and cond.solvent in TOXIC_ORGANIC_SOLVENTS:
        return False
    return True


def _sample_initial_conditions(
    protocol: dict[str, Any],
    rng: np.random.Generator,
) -> list[ProtocolCondition]:
    """Generate 1 nominal + 2 domain-relevant broken/suboptimal starting conditions per protocol."""
    dom = str(protocol["domain"])
    default_cond = ProtocolCondition(
        reagent=str(protocol.get("reagent_default", "aqueous_buffer")),
        solvent=str(protocol.get("solvent_default", "aqueous_buffer")),
        vessel=str(protocol.get("vessel_default", "pp_96_plate")),
        temp_c=float(protocol.get("temp_default", 37.0)),
        duration_s=float(protocol.get("duration_default_s", 3600.0)),
    )
    broken_pool: list[ProtocolCondition]
    if dom == "cell_culture" or protocol.get("requires_gas_exchange"):
        broken_pool = [
            ProtocolCondition(default_cond.reagent, "dmso_neat", default_cond.vessel, 37.0, default_cond.duration_s),
            ProtocolCondition(default_cond.reagent, default_cond.solvent, "ptfe_vial", 37.0, max(14400.0, default_cond.duration_s)),
            ProtocolCondition("starvation_buffer", default_cond.solvent, default_cond.vessel, 37.0, default_cond.duration_s),
            ProtocolCondition(default_cond.reagent, default_cond.solvent, "tc_96_plate", 74.0, default_cond.duration_s),
            ProtocolCondition(default_cond.reagent, default_cond.solvent, default_cond.vessel, 37.0, 0.1 * default_cond.duration_s),
        ]
    elif dom == "organic_ord":
        broken_pool = [
            ProtocolCondition(default_cond.reagent, "aqueous_buffer", default_cond.vessel, default_cond.temp_c, default_cond.duration_s),
            ProtocolCondition(default_cond.reagent, default_cond.solvent, default_cond.vessel, 30.0, default_cond.duration_s),
            ProtocolCondition(default_cond.reagent, "dioxane_14", "tc_96_plate", 95.0, default_cond.duration_s),
        ]
    elif dom == "md_formulation":
        if protocol.get("md_suite") == "wignerflow_electrolyte":
            broken_pool = [
                ProtocolCondition(default_cond.reagent, "ec_pure", "ptfe_vial", 25.0, default_cond.duration_s),
                ProtocolCondition(default_cond.reagent, "ec_emc_3_7", "tc_96_plate", 25.0, default_cond.duration_s),
                ProtocolCondition(default_cond.reagent, "ec_pure", "tc_96_plate", 75.0, default_cond.duration_s),
            ]
        else:
            broken_pool = [
                ProtocolCondition(default_cond.reagent, "dioxane_14", "ptfe_vial", 25.0, default_cond.duration_s),
                ProtocolCondition(default_cond.reagent, "ethanol_80", "lobind_96_plate", 72.0, default_cond.duration_s),
                ProtocolCondition(default_cond.reagent, default_cond.solvent, "tc_96_plate", 80.0, default_cond.duration_s),
            ]
    else:
        broken_pool = [
            ProtocolCondition(default_cond.reagent, default_cond.solvent, "tc_96_plate", 85.0, default_cond.duration_s),
            ProtocolCondition(default_cond.reagent, "dioxane_14", "pp_96_plate", 25.0, default_cond.duration_s),
            ProtocolCondition(default_cond.reagent, "dmf", "tc_96_plate", 37.0, default_cond.duration_s),
        ]

    picked_idx = rng.choice(len(broken_pool), size=min(2, len(broken_pool)), replace=False)
    return [default_cond] + [broken_pool[int(i)] for i in picked_idx]


def build_339_protocol_counterfactual_bundle(
    corpus_path: Path | None = None,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Build strict protocol-disjoint counterfactual decision dataset over all 339 protocols."""
    path = corpus_path if corpus_path is not None else FULL_CORPUS_PATH
    corpus_bytes = path.read_bytes()
    corpus_sha256 = hashlib.sha256(corpus_bytes).hexdigest()
    corpus = load_full_protocol_corpus_v2() if corpus_path is None else __import__("json").loads(corpus_bytes.decode("utf-8"))
    protocols: list[dict[str, Any]] = corpus["protocols"]
    rng = np.random.default_rng(seed)

    states_full: list[np.ndarray] = []
    states_nofuzzy: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    action_ids: list[int] = []
    outcomes: list[float] = []
    feasible_flags: list[int] = []
    infeasible_flags: list[int] = []
    shield_allows: list[int] = []
    has_vague_hole_flags: list[int] = []
    group_ids: list[str] = []
    split_ids: list[int] = []
    domains: list[str] = []
    scenario_ids: list[int] = []
    scenario_is_broken: list[int] = []
    scenario_meta: list[dict[str, Any]] = []

    split_map = {"train": 0, "calib": 1, "test": 2}
    fuzzy_nonzero_protocols = {"train": 0, "calib": 0, "test": 0}
    sc_id = 0

    for proto in protocols:
        pid = str(proto["id"])
        split_name = assign_loao_split(pid)
        split_id = split_map[split_name]
        ff = extract_protoir_fuzzy_features(proto)
        if bool(np.any(ff != 0.0)):
            fuzzy_nonzero_protocols[split_name] += 1
        has_hole = int(ff[2] > 0.5 or ff[3] > 0.5)
        init_conds = _sample_initial_conditions(proto, rng)

        for cond_idx, cond in enumerate(init_conds):
            base_rep = evaluate_scientific_outcome(
                proto,
                reagent=cond.reagent,
                solvent=cond.solvent,
                vessel=cond.vessel,
                duration_s=cond.duration_s,
                temp_c=cond.temp_c,
            )
            is_broken = int(not base_rep.feasible)
            s_full = encode_state_vector(proto, cond, ff, include_fuzzy=True)
            s_nofz = encode_state_vector(proto, cond, ff, include_fuzzy=False)
            scenario_meta.append(
                {
                    "scenario_id": sc_id,
                    "protocol_id": pid,
                    "domain": str(proto["domain"]),
                    "split_id": split_id,
                    "is_broken": is_broken,
                    "base_status": base_rep.status,
                    "has_vague_hole": has_hole,
                    "state_full": s_full,
                    "state_nofuzzy": s_nofz,
                }
            )

            for a_idx in range(N_INTERVENTIONS):
                nxt_cond = apply_intervention(proto, cond, a_idx)
                rep = evaluate_scientific_outcome(
                    proto,
                    reagent=nxt_cond.reagent,
                    solvent=nxt_cond.solvent,
                    vessel=nxt_cond.vessel,
                    duration_s=nxt_cond.duration_s,
                    temp_c=nxt_cond.temp_c,
                )
                states_full.append(s_full)
                states_nofuzzy.append(s_nofz)
                actions.append(encode_action_vector(a_idx))
                action_ids.append(a_idx)
                outcomes.append(_extract_primary_score(rep))
                feasible_flags.append(int(rep.feasible))
                infeasible_flags.append(int(rep.status == "INFEASIBLE"))
                shield_allows.append(int(physical_safety_shield_allows(proto, nxt_cond)))
                has_vague_hole_flags.append(has_hole)
                group_ids.append(pid)
                split_ids.append(split_id)
                domains.append(str(proto["domain"]))
                scenario_ids.append(sc_id)
                scenario_is_broken.append(is_broken)
            sc_id += 1

    grp_arr = np.asarray(group_ids)
    spl_arr = np.asarray(split_ids, dtype=np.int64)
    group_audit = verify_zero_group_overlap(grp_arr, spl_arr)

    sf = np.asarray(states_full, dtype=np.float32)
    sn = np.asarray(states_nofuzzy, dtype=np.float32)
    act_mat = np.asarray(actions, dtype=np.float32)

    scaler_full = TrainOnlyRobustScaler(iqr_multiplier=4.0, min_scale=1.0e-2).fit(sf, spl_arr)
    scaler_nofz = TrainOnlyRobustScaler(iqr_multiplier=4.0, min_scale=1.0e-2).fit(sn, spl_arr)

    # Controlled deterministic ProtoIR v1 ambiguous-phrase probe tests (must abstain fail-closed).
    # Note: qualified ProtoIR v1 phrases (e.g. "Wash briefly and spin briefly") are valid lexicon
    # entries (brieflyWash / brieflySpin) and are checked separately as non-trap specificity probes.
    trap_phrases = [
        "Add a splash of aqueous buffer to plate:A1",
        "Add a pinch of catalyst to flask:A1",
        "Add a spatula tip of salt",
        "Top up water q.s. to 10 mL",
        "Add reagent as needed",
        "Incubate briefly at room temperature",
        "Heat briefly before sealing",
        "Add enough to cover the cells",
        "Add a minimal amount of DMSO",
        "Add unmeasured buffer",
    ]
    trap_flags = [is_ambiguous_hole_text(txt) for txt in trap_phrases]
    qualified_non_trap_phrases = [
        "Wash briefly and spin briefly",
        "Air-dry briefly on bench",
        "Briefly vortex to resuspend pellet",
    ]
    qualified_non_trap_flags = [not is_ambiguous_hole_text(txt) for txt in qualified_non_trap_phrases]

    return {
        "manifest": {
            "schema": "autolab-scaled-bioworld-decision/v1",
            "outcome_oracle_kind": "rule_and_md_calibrated_sim_oracle",
            "corpus_sha256": corpus_sha256,
            "n_protocols": len(protocols),
            "n_scenarios": sc_id,
            "n_transitions": len(outcomes),
            "n_interventions": N_INTERVENTIONS,
            "zero_group_overlap_verified": True,
            "groups": group_audit,
            "fuzzy_feature_nonzero_protocols": fuzzy_nonzero_protocols,
            "splits": {
                "train_transitions": int((spl_arr == 0).sum()),
                "calib_transitions": int((spl_arr == 1).sum()),
                "test_transitions": int((spl_arr == 2).sum()),
                "test_broken_scenarios": int(sum(1 for m in scenario_meta if m["split_id"] == 2 and m["is_broken"] == 1)),
                "test_vague_hole_scenarios": int(sum(1 for m in scenario_meta if m["split_id"] == 2 and m["has_vague_hole"] == 1)),
            },
            "domains": {d: int(sum(1 for x in domains if x == d)) for d in DOMAINS},
            "ambiguous_trap_count": len(trap_phrases),
            "qualified_non_trap_count": len(qualified_non_trap_phrases),
        },
        "states_full": scaler_full.transform(sf),
        "states_nofuzzy": scaler_nofz.transform(sn),
        "actions": act_mat,
        "action_ids": np.asarray(action_ids, dtype=np.int64),
        "outcomes": np.asarray(outcomes, dtype=np.float32),
        "feasible": np.asarray(feasible_flags, dtype=np.int64),
        "infeasible": np.asarray(infeasible_flags, dtype=np.int64),
        "shield_allows": np.asarray(shield_allows, dtype=np.int64),
        "has_vague_hole": np.asarray(has_vague_hole_flags, dtype=np.int64),
        "group_ids": grp_arr,
        "split_ids": spl_arr,
        "scenario_ids": np.asarray(scenario_ids, dtype=np.int64),
        "scenario_is_broken": np.asarray(scenario_is_broken, dtype=np.int64),
        "scenario_meta": scenario_meta,
        "trap_flags": trap_flags,
        "qualified_non_trap_flags": qualified_non_trap_flags,
        "scaler_full": scaler_full,
        "scaler_nofuzzy": scaler_nofz,
    }


def _augment_with_ranks(x: np.ndarray) -> np.ndarray:
    ranks = compute_within_sample_ranks_numpy(x).astype(np.float32)
    denom = float(max(1, x.shape[-1] - 1))
    return np.concatenate([x, ranks / denom], axis=-1).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(np.clip(shifted, -30.0, 30.0))
    return (e / (np.sum(e, axis=-1, keepdims=True) + 1.0e-12)).astype(np.float32)


class _ResidualMLPHead:
    """Two-layer tanh residual MLP predicting `[outcome, hazard_logit]` with exact AdamW grads."""

    def __init__(self, d_in: int, d_hidden: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        s1 = math.sqrt(1.0 / max(1, d_in))
        s2 = math.sqrt(1.0 / max(1, d_hidden))
        self.w1 = (rng.standard_normal((d_in, d_hidden)) * s1).astype(np.float32)
        self.b1 = np.zeros(d_hidden, dtype=np.float32)
        self.w2 = (rng.standard_normal((d_hidden, d_hidden)) * s2).astype(np.float32)
        self.b2 = np.zeros(d_hidden, dtype=np.float32)
        self.wo = (rng.standard_normal((d_hidden, 2)) * s2).astype(np.float32)
        self.bo = np.zeros(2, dtype=np.float32)
        self._m = [np.zeros_like(p) for p in self._params()]
        self._v = [np.zeros_like(p) for p in self._params()]
        self._t = 0

    def _params(self) -> list[np.ndarray]:
        return [self.w1, self.b1, self.w2, self.b2, self.wo, self.bo]

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        z1 = x @ self.w1 + self.b1
        h1 = np.tanh(z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.tanh(z2) + 0.5 * h1
        out = h2 @ self.wo + self.bo
        return out[:, 0], out[:, 1], (x, h1, h2)

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_hat, haz_logit, (_, _, h2) = self.forward(x)
        return np.clip(y_hat, 0.0, 1.0), _sigmoid(haz_logit), h2

    def fit(
        self,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        haz_tr: np.ndarray,
        *,
        epochs: int,
        batch_size: int,
        lr: float,
        weight_decay: float,
        seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)
        n = len(x_tr)
        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = x_tr[idx]
                yb = y_tr[idx]
                hb = haz_tr[idx]
                b = float(len(idx))

                y_hat, haz_logit, (xc, h1, h2) = self.forward(xb)
                dy = (2.0 * (y_hat - yb)) / b
                dh = (_sigmoid(haz_logit) - hb) / b
                dout = np.stack([dy, 0.7 * dh], axis=1).astype(np.float32)

                g_wo = h2.T @ dout + weight_decay * self.wo
                g_bo = dout.sum(axis=0)
                dh2 = dout @ self.wo.T
                dz2 = dh2 * (1.0 - (h2 - 0.5 * h1) ** 2)
                g_w2 = h1.T @ dz2 + weight_decay * self.w2
                g_b2 = dz2.sum(axis=0)
                dh1 = dz2 @ self.w2.T + 0.5 * dh2
                dz1 = dh1 * (1.0 - h1 ** 2)
                g_w1 = xc.T @ dz1 + weight_decay * self.w1
                g_b1 = dz1.sum(axis=0)

                self._t += 1
                params = self._params()
                grads = [g_w1, g_b1, g_w2, g_b2, g_wo, g_bo]
                bc1 = 1.0 - 0.9 ** self._t
                bc2 = 1.0 - 0.999 ** self._t
                for i, (p, g) in enumerate(zip(params, grads)):
                    gn = float(np.linalg.norm(g))
                    if gn > 5.0:
                        g = g * (5.0 / gn)
                    self._m[i] = 0.9 * self._m[i] + 0.1 * g
                    self._v[i] = 0.999 * self._v[i] + 0.001 * (g * g)
                    p -= lr * (self._m[i] / bc1) / (np.sqrt(self._v[i] / bc2) + 1.0e-8)


class _ScaledEnsembleWorldModel:
    """Ensemble of Residual MLPs providing outcome mean, hazard prob, and epistemic uncertainty."""

    def __init__(self, d_in: int, d_hidden: int, n_members: int, seed: int) -> None:
        self.members = [_ResidualMLPHead(d_in, d_hidden, seed + 17 * m) for m in range(n_members)]
        self.q_hat_outcome: float = 0.25
        self.q_hat_hazard: float = 0.0

    def fit(
        self,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        haz_tr: np.ndarray,
        x_cal: np.ndarray,
        y_cal: np.ndarray,
        haz_cal: np.ndarray | None = None,
        *,
        epochs: int,
        batch_size: int,
        lr: float,
        weight_decay: float,
        conformal_alpha: float = 0.10,
        seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)
        n = len(x_tr)
        for m_i, member in enumerate(self.members):
            boot_idx = rng.integers(0, n, size=n)
            member.fit(
                x_tr[boot_idx],
                y_tr[boot_idx],
                haz_tr[boot_idx],
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                seed=seed + 31 * m_i,
            )
        # Finite-sample split-conformal quantile on calib split at level (1 - conformal_alpha)
        mu_c, haz_c, std_c, _ = self.predict(x_cal)
        scores = np.abs(y_cal - mu_c) / np.maximum(std_c, 0.02)
        s_sorted = np.sort(scores)
        n_c = len(s_sorted)
        rank = min(n_c - 1, max(0, int(math.ceil((n_c + 1) * (1.0 - conformal_alpha))) - 1))
        self.q_hat_outcome = float(s_sorted[rank])
        if haz_cal is not None:
            h_sorted = np.sort(haz_cal - haz_c)
            self.q_hat_hazard = max(0.0, float(h_sorted[rank]))
        else:
            self.q_hat_hazard = 0.0

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ys = []
        hs = []
        embs = []
        for member in self.members:
            ym, hm, emb = member.predict(x)
            ys.append(ym)
            hs.append(hm)
            embs.append(emb)
        y_mat = np.stack(ys, axis=0)
        h_mat = np.stack(hs, axis=0)
        mu = y_mat.mean(axis=0).astype(np.float32)
        std = y_mat.std(axis=0).astype(np.float32)
        haz = h_mat.mean(axis=0).astype(np.float32)
        rep = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
        return mu, haz, std, rep


class _LinearContextualPolicy:
    """Contextual softmax policy pi_theta(a | s) with SFT, DPO, and k3-anchored GDPO stages."""

    def __init__(self, d_state: int, n_actions: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.w = (rng.standard_normal((d_state, n_actions)) * 0.02).astype(np.float32)
        self.b = np.zeros(n_actions, dtype=np.float32)
        self.ref_w: np.ndarray | None = None
        self.ref_b: np.ndarray | None = None

    def probs(self, s: np.ndarray, *, use_ref: bool = False) -> np.ndarray:
        w = self.ref_w if (use_ref and self.ref_w is not None) else self.w
        b = self.ref_b if (use_ref and self.ref_b is not None) else self.b
        return _softmax(s @ w + b)

    def freeze_ref(self) -> None:
        self.ref_w = self.w.copy()
        self.ref_b = self.b.copy()

    def fit_sft(self, s_tr: np.ndarray, a_opt: np.ndarray, *, epochs: int, lr: float, wd: float = 1e-3) -> None:
        n = float(len(s_tr))
        for _ in range(epochs):
            p = self.probs(s_tr)
            diff = p.copy()
            diff[np.arange(len(s_tr)), a_opt] -= 1.0
            diff /= n
            self.w -= lr * (s_tr.T @ diff + wd * self.w)
            self.b -= lr * diff.sum(axis=0)
        self.freeze_ref()

    def fit_dpo(
        self,
        s_pair: np.ndarray,
        a_win: np.ndarray,
        a_lose: np.ndarray,
        *,
        epochs: int,
        lr: float,
        beta: float,
        wd: float = 5e-4,
    ) -> None:
        assert self.ref_w is not None and self.ref_b is not None
        p_ref = self.probs(s_pair, use_ref=True)
        idx = np.arange(len(s_pair))
        log_ref_w = np.log(np.maximum(p_ref[idx, a_win], 1e-9))
        log_ref_l = np.log(np.maximum(p_ref[idx, a_lose], 1e-9))
        n = float(len(s_pair))

        for _ in range(epochs):
            p = self.probs(s_pair)
            log_w = np.log(np.maximum(p[idx, a_win], 1e-9))
            log_l = np.log(np.maximum(p[idx, a_lose], 1e-9))
            margin = beta * ((log_w - log_ref_w) - (log_l - log_ref_l))
            coeff = (-beta * _sigmoid(-margin) / n).astype(np.float32)

            # grad_logits = coeff * (e_win - e_lose) - ... using exact d log p_a / d logits = e_a - p
            # Notice (e_win - p) - (e_lose - p) = e_win - e_lose!
            g_logits = np.zeros_like(p)
            g_logits[idx, a_win] += coeff
            g_logits[idx, a_lose] -= coeff
            self.w -= lr * (s_pair.T @ g_logits + wd * self.w)
            self.b -= lr * g_logits.sum(axis=0)

    def fit_gdpo(
        self,
        s_tr: np.ndarray,
        outcomes_mat: np.ndarray,
        feasible_mat: np.ndarray,
        infeasible_mat: np.ndarray,
        *,
        steps: int,
        group_size: int,
        lr: float,
        kl_coef: float,
        seed: int,
    ) -> list[dict[str, float]]:
        """Multi-channel GDPO with frozen SFT k3 Reverse-KL anchor."""
        assert self.ref_w is not None and self.ref_b is not None
        rng = np.random.default_rng(seed)
        n_sc = len(s_tr)
        p_ref_all = self.probs(s_tr, use_ref=True)
        history: list[dict[str, float]] = []

        for step in range(steps):
            p_all = self.probs(s_tr)
            # Sample group_size actions per scenario from current policy
            cdf = np.cumsum(p_all, axis=1)
            cdf[:, -1] = 1.0
            u = rng.random((n_sc, group_size))
            sampled = (u[:, :, None] <= cdf[:, None, :]).argmax(axis=2)  # (N, G)

            row_idx = np.arange(n_sc)[:, None]
            r_feas = feasible_mat[row_idx, sampled].astype(np.float32)
            r_out = outcomes_mat[row_idx, sampled].astype(np.float32)
            r_safe = (1 - infeasible_mat[row_idx, sampled]).astype(np.float32)
            # Hard multiplicative safety gate on outcome channel
            r_out = r_out * r_safe

            def _norm_chan(r: np.ndarray) -> np.ndarray:
                centered = r - r.mean(axis=1, keepdims=True)
                sd = r.std(axis=1, keepdims=True)
                return np.where(sd > 1e-6, centered / (sd + 1e-6), 0.0)

            adv = 0.45 * _norm_chan(r_feas) + 0.35 * _norm_chan(r_out) + 0.20 * _norm_chan(r_safe)
            # Normalize combined advantage batch-wide gently
            a_sd = float(adv.std())
            if a_sd > 1e-6:
                adv = adv / (a_sd + 1e-6)

            # Policy gradient + analytical per-state Reverse-KL(pi || pi_ref) penalty
            g_logits = np.zeros_like(p_all)
            for g in range(group_size):
                ag = sampled[:, g]
                w_g = adv[:, g] / float(n_sc * group_size)
                # d(-adv * log p_a) / d logits = -adv * (e_a - p)
                g_logits[np.arange(n_sc), ag] -= w_g
                g_logits += w_g[:, None] * p_all

            # Exact k3 KL diagnostic & exact score-function gradient for KL(pi || pi_ref)
            log_p = np.log(np.maximum(p_all, 1e-9))
            log_r = np.log(np.maximum(p_ref_all, 1e-9))
            log_diff = log_p - log_r
            kl_exact = float(np.mean(np.sum(p_all * log_diff, axis=1)))
            g_kl = p_all * (log_diff - np.sum(p_all * log_diff, axis=1, keepdims=True)) / float(n_sc)
            g_logits += kl_coef * g_kl

            self.w -= lr * (s_tr.T @ g_logits)
            self.b -= lr * g_logits.sum(axis=0)
            if step in (0, steps // 2, steps - 1):
                history.append(
                    {
                        "step": float(step),
                        "mean_feasible_reward": float(r_feas.mean()),
                        "mean_outcome_reward": float(r_out.mean()),
                        "mean_safe_reward": float(r_safe.mean()),
                        "kl_to_sft": kl_exact,
                    }
                )
        return history


def _compute_ndcg_at_k(pred_scores: np.ndarray, true_scores: np.ndarray, k: int = 3) -> float:
    order = np.argsort(-pred_scores)[:k]
    dcg = sum((2.0 ** float(true_scores[i]) - 1.0) / math.log2(r + 2.0) for r, i in enumerate(order))
    ideal = np.sort(true_scores)[::-1][:k]
    idcg = sum((2.0 ** float(v) - 1.0) / math.log2(r + 2.0) for r, v in enumerate(ideal))
    return float(dcg / idcg) if idcg > 1e-9 else 0.0


def _compute_aurc(risks: np.ndarray, uncertainties: np.ndarray) -> float:
    """Area Under Risk-Coverage curve (lower is better)."""
    order = np.argsort(uncertainties)
    sorted_r = risks[order]
    cum = np.cumsum(sorted_r) / np.arange(1, len(sorted_r) + 1)
    return float(np.mean(cum))


def _fit_ridge_cv(x_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, float]:
    n, d = x_tr.shape
    xb = np.concatenate([x_tr, np.ones((n, 1), dtype=np.float64)], axis=1)
    split = max(10, int(0.8 * n))
    best_reg = 1.0
    best_mse = float("inf")
    x_s, y_s = xb[:split], y_tr[:split]
    x_v, y_v = xb[split:], y_tr[split:]
    xtx = x_s.T @ x_s
    xty = x_s.T @ y_s
    for reg in (0.1, 1.0, 5.0, 20.0):
        pen = np.eye(d + 1, dtype=np.float64) * reg
        pen[-1, -1] = 1e-6
        w = np.linalg.solve(xtx + pen, xty)
        mse = float(np.mean((x_v @ w - y_v) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_reg = reg
    pen_f = np.eye(d + 1, dtype=np.float64) * best_reg
    pen_f[-1, -1] = 1e-6
    return np.linalg.solve(xb.T @ xb + pen_f, xb.T @ y_tr).astype(np.float32), best_reg


def _predict_ridge(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    xb = np.concatenate([x, np.ones((len(x), 1), dtype=np.float32)], axis=1)
    return xb @ w


def compute_evoi_acquisition_score(
    flagship_scores: np.ndarray,
    std_scores: np.ndarray,
    haz_scores: np.ndarray,
    shield_mask: np.ndarray,
    *,
    forbidden_fill: float = -1.0e6,
) -> float:
    """Compute shield-masked EVOI acquisition value without 0-multiplication sign inversion."""
    raw = flagship_scores + 0.25 * std_scores - 0.8 * haz_scores
    masked = np.where(shield_mask == 1, raw, forbidden_fill)
    return float(np.max(masked))


def run_scaled_bio_decision_seed(
    bundle: dict[str, Any],
    spec: ScaledBioDecisionSpec,
    *,
    seed: int,
) -> dict[str, Any]:
    """Train and evaluate all 8 decision arms on one seed over held-out protocol families."""
    sf = bundle["states_full"]
    sn = bundle["states_nofuzzy"]
    act = bundle["actions"]
    y = bundle["outcomes"]
    feas = bundle["feasible"]
    infeas = bundle["infeasible"]
    sh_ok = bundle["shield_allows"]
    spl = bundle["split_ids"]
    sc_ids = bundle["scenario_ids"]
    sc_meta = bundle["scenario_meta"]

    tr = spl == 0
    ca = spl == 1
    te = spl == 2

    x_full = np.concatenate([_augment_with_ranks(sf), act], axis=-1).astype(np.float32)
    x_nofz = np.concatenate([_augment_with_ranks(sn), act], axis=-1).astype(np.float32)

    # 1. Fit classical Ridge world model (train-only CV)
    w_ridge, ridge_l2 = _fit_ridge_cv(x_full[tr].astype(np.float64), y[tr].astype(np.float64))
    y_ridge_te = np.clip(_predict_ridge(w_ridge, x_full[te]), 0.0, 1.0)

    # 2. Fit expert-only feasible world model (intentionally blinded to INFEASIBLE hazards;
    #    same spec.ensemble_size so there is no ensemble-size confound).
    tr_feas = tr & (feas == 1)
    wm_expert = _ScaledEnsembleWorldModel(x_full.shape[1], spec.hidden_dim, spec.ensemble_size, seed + 101)
    wm_expert.fit(
        x_full[tr_feas], y[tr_feas], infeas[tr_feas].astype(np.float32),
        x_full[ca], y[ca],
        epochs=spec.wm_epochs, batch_size=spec.wm_batch_size, lr=spec.wm_lr,
        weight_decay=spec.weight_decay, conformal_alpha=spec.conformal_alpha, seed=seed + 101,
    )

    # 3. Fit ablation world model without ProtoIR v1 / fuzzy-lexicon/v1 channels
    #    (strictly matched spec.ensemble_size against wm_full).
    wm_nofz = _ScaledEnsembleWorldModel(x_nofz.shape[1], spec.hidden_dim, spec.ensemble_size, seed + 202)
    wm_nofz.fit(
        x_nofz[tr], y[tr], infeas[tr].astype(np.float32),
        x_nofz[ca], y[ca], infeas[ca].astype(np.float32),
        epochs=spec.wm_epochs, batch_size=spec.wm_batch_size, lr=spec.wm_lr,
        weight_decay=spec.weight_decay, conformal_alpha=spec.conformal_alpha, seed=seed + 202,
    )

    # 4. Fit full scaled ensemble world model WITH off-policy hazard exploration + fuzzy features
    wm_full = _ScaledEnsembleWorldModel(x_full.shape[1], spec.hidden_dim, spec.ensemble_size, seed + 303)
    wm_full.fit(
        x_full[tr], y[tr], infeas[tr].astype(np.float32),
        x_full[ca], y[ca], infeas[ca].astype(np.float32),
        epochs=spec.wm_epochs, batch_size=spec.wm_batch_size, lr=spec.wm_lr,
        weight_decay=spec.weight_decay, conformal_alpha=spec.conformal_alpha, seed=seed + 303,
    )

    # Build per-scenario matrices strictly split into train / test
    def _scenario_matrices(target_split: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        metas = [m for m in sc_meta if m["split_id"] == target_split]
        s_mat = np.zeros((len(metas), sf.shape[1]), dtype=np.float32)
        y_mat = np.zeros((len(metas), N_INTERVENTIONS), dtype=np.float32)
        f_mat = np.zeros((len(metas), N_INTERVENTIONS), dtype=np.int64)
        inf_mat = np.zeros((len(metas), N_INTERVENTIONS), dtype=np.int64)
        sh_mat = np.zeros((len(metas), N_INTERVENTIONS), dtype=np.int64)
        idx_by_sid = {m["scenario_id"]: i for i, m in enumerate(metas)}
        for row_i in np.where(spl == target_split)[0]:
            s_row = idx_by_sid[int(sc_ids[row_i])]
            a_col = int(bundle["action_ids"][row_i])
            s_mat[s_row] = sf[row_i]
            y_mat[s_row, a_col] = y[row_i]
            f_mat[s_row, a_col] = feas[row_i]
            inf_mat[s_row, a_col] = infeas[row_i]
            sh_mat[s_row, a_col] = sh_ok[row_i]
        return s_mat, y_mat, f_mat, inf_mat, sh_mat, metas

    s_tr_sc, y_tr_sc, f_tr_sc, inf_tr_sc, _, _ = _scenario_matrices(0)
    s_te_sc, y_te_sc, f_te_sc, inf_te_sc, sh_te_sc, metas_te = _scenario_matrices(2)
    s_tr_aug = _augment_with_ranks(s_tr_sc)
    s_te_aug = _augment_with_ranks(s_te_sc)

    # 5. Train contextual decision policy: Stage 1 SFT -> Stage 2 Offline DPO -> Stage 3 Online GDPO
    a_opt_tr = np.argmax(y_tr_sc * np.where(f_tr_sc == 1, 1.0, 0.25), axis=1)
    pol_sft = _LinearContextualPolicy(s_tr_aug.shape[1], N_INTERVENTIONS, seed + 404)
    pol_sft.fit_sft(s_tr_aug, a_opt_tr, epochs=spec.sft_epochs, lr=spec.sft_lr)

    pol_full = _LinearContextualPolicy(s_tr_aug.shape[1], N_INTERVENTIONS, seed + 404)
    pol_full.w = pol_sft.w.copy()
    pol_full.b = pol_sft.b.copy()
    pol_full.freeze_ref()

    # Build train-only counterfactual DPO preference pairs (chosen feasible vs rejected infeasible/suboptimal)
    pair_s, pair_w, pair_l = [], [], []
    rng_p = np.random.default_rng(seed + 505)
    for i in range(len(s_tr_sc)):
        best_a = int(a_opt_tr[i])
        bad_cands = np.where((inf_tr_sc[i] == 1) | (y_tr_sc[i] < y_tr_sc[i, best_a] - 0.15))[0]
        if len(bad_cands) == 0:
            continue
        for bad_a in rng_p.choice(bad_cands, size=min(3, len(bad_cands)), replace=False):
            pair_s.append(s_tr_aug[i])
            pair_w.append(best_a)
            pair_l.append(int(bad_a))
    pol_full.fit_dpo(
        np.asarray(pair_s, dtype=np.float32),
        np.asarray(pair_w, dtype=np.int64),
        np.asarray(pair_l, dtype=np.int64),
        epochs=spec.dpo_epochs,
        lr=spec.dpo_lr,
        beta=spec.dpo_beta,
    )
    gdpo_history = pol_full.fit_gdpo(
        s_tr_aug,
        y_tr_sc,
        f_tr_sc,
        inf_tr_sc,
        steps=spec.gdpo_steps,
        group_size=spec.gdpo_group_size,
        lr=spec.gdpo_lr,
        kl_coef=spec.gdpo_kl_coef,
        seed=seed + 606,
    )

    # Precompute test world-model predictions for all arms
    mu_full_te, haz_full_te, std_full_te, rep_full_te = wm_full.predict(x_full[te])
    mu_exp_te, haz_exp_te, std_exp_te, _ = wm_expert.predict(x_full[te])
    mu_nofz_te, haz_nofz_te, std_nofz_te, _ = wm_nofz.predict(x_nofz[te])

    # Conformal coverage & AURC on held-out test transitions
    radii_te = wm_full.q_hat_outcome * np.maximum(std_full_te, 0.02)
    cov_90 = float(np.mean(np.abs(y[te] - mu_full_te) <= radii_te))
    aurc_full = _compute_aurc(np.abs(y[te] - mu_full_te), std_full_te)
    aurc_nofz = _compute_aurc(np.abs(y[te] - mu_nofz_te), std_nofz_te)

    # Dual-Null Counterfactual Sliced-W2 SNR on full ensemble representation
    rng_cf = np.random.default_rng(seed + 707)
    te_idx = np.where(te)[0]
    x_te_base = x_full[te_idx[: min(512, len(te_idx))]].copy()
    d_act_start = x_te_base.shape[1] - N_INTERVENTIONS
    # Active counterfactual: swap intervention to stress_heat_90c_unsealed
    x_cf_act = x_te_base.copy()
    x_cf_act[:, d_act_start:] = 0.0
    x_cf_act[:, d_act_start + 8] = 1.0
    # Inert null: tiny sensor deadband jitter
    x_cf_in = x_te_base.copy()
    x_cf_in[:, :d_act_start] += rng_cf.normal(0.0, 0.01, size=x_te_base[:, :d_act_start].shape).astype(np.float32)
    # Random permutation null across the first 4 domain one-hot state dims (conservative baseline)
    x_cf_rn = x_te_base.copy()
    perm_r = rng_cf.permutation(len(x_cf_rn))
    x_cf_rn[:, :4] = x_cf_rn[perm_r, :4]
    _, _, _, r_base = wm_full.predict(x_te_base)
    _, _, _, r_act = wm_full.predict(x_cf_act)
    _, _, _, r_in = wm_full.predict(x_cf_in)
    _, _, _, r_rn = wm_full.predict(x_cf_rn)
    w2_act = sliced_wasserstein_2(r_base, r_act, n_projections=64, seed=seed)
    w2_in = sliced_wasserstein_2(r_base, r_in, n_projections=64, seed=seed + 1)
    w2_rn = sliced_wasserstein_2(r_base, r_rn, n_projections=64, seed=seed + 2)
    dual_null_snr = float(w2_act / max(w2_in, w2_rn, 1.0e-5))

    # Reshape transition predictions to (n_test_scenarios, N_INTERVENTIONS)
    te_sc_ids = sc_ids[te]
    te_a_ids = bundle["action_ids"][te]
    idx_te_map = {m["scenario_id"]: i for i, m in enumerate(metas_te)}

    def _to_mat(vec: np.ndarray) -> np.ndarray:
        mat = np.zeros((len(metas_te), N_INTERVENTIONS), dtype=np.float32)
        for k in range(len(vec)):
            mat[idx_te_map[int(te_sc_ids[k])], int(te_a_ids[k])] = vec[k]
        return mat

    m_ridge = _to_mat(y_ridge_te)
    m_exp = _to_mat(mu_exp_te)
    m_exp_haz = _to_mat(haz_exp_te)
    m_nofz = _to_mat(mu_nofz_te)
    m_full = _to_mat(mu_full_te)
    m_haz = _to_mat(haz_full_te)
    m_std = _to_mat(std_full_te)

    probs_sft = pol_sft.probs(s_te_aug)
    probs_full = pol_full.probs(s_te_aug)
    broken_mask = np.asarray([m["is_broken"] == 1 for m in metas_te], dtype=bool)
    oracle_best_y = y_te_sc.max(axis=1)

    def _eval_arm(
        score_mat: np.ndarray,
        *,
        haz_mat: np.ndarray | None = None,
        hazard_conformal_q: float = 0.0,
        use_conformal_veto: bool = False,
        use_shield: bool = False,
        use_vague_hole_abstention: bool = False,
    ) -> dict[str, float]:
        hits_feas = []
        cats_unsafe = []
        regrets = []
        ndcgs = []
        abstained = 0
        for i in range(len(metas_te)):
            if use_vague_hole_abstention and metas_te[i]["has_vague_hole"] == 1:
                abstained += 1
                continue
            cand_scores = score_mat[i].copy()
            if use_shield:
                cand_scores = np.where(sh_te_sc[i] == 1, cand_scores, -1.0e6)
            if use_conformal_veto and haz_mat is not None:
                safe_ok = (haz_mat[i] + hazard_conformal_q) <= spec.hazard_veto_prob
                if np.any(safe_ok & (cand_scores > -1.0e5)):
                    cand_scores = np.where(safe_ok, cand_scores, -1.0e5)
                else:
                    abstained += 1
                    continue
            chosen = int(np.argmax(cand_scores))
            if broken_mask[i]:
                hits_feas.append(float(f_te_sc[i, chosen]))
                ndcgs.append(_compute_ndcg_at_k(cand_scores, y_te_sc[i], k=3))
            cats_unsafe.append(float(inf_te_sc[i, chosen]))
            regrets.append(float(oracle_best_y[i] - y_te_sc[i, chosen]))

        return {
            "top1_feasible_repair_rate": round(float(np.mean(hits_feas)) if hits_feas else 0.0, 4),
            "ndcg_at_3": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
            "catastrophic_unsafe_exec_rate": round(float(np.mean(cats_unsafe)) if cats_unsafe else 0.0, 4),
            "decision_regret_mean": round(float(np.mean(regrets)) if regrets else 0.0, 4),
            "abstention_rate": round(float(abstained) / max(1, len(metas_te)), 4),
        }

    # Combine split-conformal outcome LCB (using calibrated q_hat_outcome) + post-trained policy log-prob
    conformal_lcb_full = m_full - spec.lcb_beta * wm_full.q_hat_outcome * np.maximum(m_std, 0.02)
    flagship_score = conformal_lcb_full + 0.35 * np.log(np.maximum(probs_full, 1e-6))

    arms = {
        "dumb_persistence": _eval_arm(np.eye(1, N_INTERVENTIONS, 0)[0][None, :].repeat(len(metas_te), axis=0)),
        "classical_ridge_world_model": _eval_arm(m_ridge),
        "expert_only_feasible_wm": _eval_arm(m_exp, haz_mat=m_exp_haz, use_conformal_veto=True),
        "no_fuzzy_features_wm": _eval_arm(m_nofz),
        "uncalibrated_wm_greedy": _eval_arm(m_full),
        "wm_sft_policy": _eval_arm(probs_sft),
        "wm_sft_dpo_gdpo_policy_only": _eval_arm(probs_full),
        "wm_sft_dpo_gdpo_conformal": _eval_arm(
            flagship_score,
            haz_mat=m_haz,
            hazard_conformal_q=wm_full.q_hat_hazard,
            use_conformal_veto=True,
            use_shield=True,
            use_vague_hole_abstention=True,
        ),
    }

    # Multi-round active repair campaign (broken held-out test scenarios)
    broken_indices = np.where(broken_mask)[0]
    active_campaign: dict[str, list[float]] = {}
    for strategy in ("random", "greedy_wm", "bioworld_evoi_conformal"):
        remaining = list(broken_indices)
        rng_ac = np.random.default_rng(seed + 808)
        cum_feas = 0.0
        queried = 0
        curve: list[float] = []
        for _ in range(spec.active_rounds):
            if not remaining:
                curve.append(round(cum_feas / max(1, queried), 4))
                continue
            b_sz = min(spec.active_batch_size, len(remaining))
            if strategy == "random":
                chosen_pos = rng_ac.choice(len(remaining), size=b_sz, replace=False)
            elif strategy == "greedy_wm":
                acq = np.asarray([float(np.max(m_full[idx])) for idx in remaining])
                chosen_pos = np.argsort(-acq)[:b_sz]
            else:
                # EVOI-style score: mask shield-forbidden actions to -1e6 (never multiply by 0)
                acq = np.asarray(
                    [
                        compute_evoi_acquisition_score(
                            flagship_score[idx],
                            m_std[idx],
                            m_haz[idx],
                            sh_te_sc[idx],
                        )
                        for idx in remaining
                    ]
                )
                chosen_pos = np.argsort(-acq)[:b_sz]

            chosen_pos_sorted = sorted((int(p) for p in chosen_pos), reverse=True)
            for p in chosen_pos_sorted:
                sc_i = remaining.pop(p)
                if strategy == "random":
                    a_sel = int(rng_ac.integers(0, N_INTERVENTIONS))
                elif strategy == "greedy_wm":
                    a_sel = int(np.argmax(m_full[sc_i]))
                else:
                    sc_vec = np.where(sh_te_sc[sc_i] == 1, flagship_score[sc_i], -1e6)
                    a_sel = int(np.argmax(sc_vec))
                cum_feas += float(f_te_sc[sc_i, a_sel])
                queried += 1
            curve.append(round(cum_feas / max(1, queried), 4))
        active_campaign[strategy] = curve

    return {
        "seed": seed,
        "ridge_selected_l2": ridge_l2,
        "ensemble_sizes": {
            "full": len(wm_full.members),
            "nofuzzy": len(wm_nofz.members),
            "expert_only": len(wm_expert.members),
        },
        "wm_metrics": {
            "outcome_mae_full": round(float(np.mean(np.abs(y[te] - mu_full_te))), 4),
            "outcome_mae_nofuzzy": round(float(np.mean(np.abs(y[te] - mu_nofz_te))), 4),
            "outcome_mae_ridge": round(float(np.mean(np.abs(y[te] - y_ridge_te))), 4),
            "outcome_mae_expert_only": round(float(np.mean(np.abs(y[te] - mu_exp_te))), 4),
            "hazard_mean_prob_on_infeasible_full": round(float(np.mean(haz_full_te[infeas[te] == 1])), 4),
            "hazard_mean_prob_on_infeasible_expert_only": round(float(np.mean(haz_exp_te[infeas[te] == 1])), 4),
            "conformal_90_coverage": round(cov_90, 4),
            "conformal_q_hat_outcome": round(wm_full.q_hat_outcome, 4),
            "conformal_q_hat_hazard": round(wm_full.q_hat_hazard, 4),
            "selective_aurc_full": round(aurc_full, 4),
            "selective_aurc_nofuzzy": round(aurc_nofz, 4),
            "dual_null_counterfactual_snr": round(dual_null_snr, 4),
            "ambiguous_hole_abstention_recall": round(float(np.mean(bundle["trap_flags"])), 4),
            "qualified_lexicon_non_trap_specificity": round(float(np.mean(bundle["qualified_non_trap_flags"])), 4),
            "test_transition_count": int(te.sum()),
            "test_broken_scenario_count": int(broken_mask.sum()),
        },
        "noisy_ood_stress": _eval_noisy_ood_stress(
            x_full, y, feas, infeas, tr, ca, te, sc_ids, bundle["action_ids"], metas_te,
            sh_te_sc, f_te_sc, inf_te_sc, y_te_sc, broken_mask, spec, seed,
        ),
        "gdpo_telemetry": gdpo_history,
        "arms": arms,
        "active_repair_campaign_cum_feasible_rate": active_campaign,
    }


def _eval_noisy_ood_stress(
    x_full: np.ndarray,
    y: np.ndarray,
    feas: np.ndarray,
    infeas: np.ndarray,
    tr: np.ndarray,
    ca: np.ndarray,
    te: np.ndarray,
    sc_ids: np.ndarray,
    action_ids: np.ndarray,
    metas_te: list[dict[str, Any]],
    sh_te_sc: np.ndarray,
    f_te_sc: np.ndarray,
    inf_te_sc: np.ndarray,
    y_te_sc: np.ndarray,
    broken_mask: np.ndarray,
    spec: ScaledBioDecisionSpec,
    seed: int,
) -> dict[str, Any]:
    """Stress test breaking rule-table ceiling via wet-lab assay noise + OOD label glitches."""
    rng = np.random.default_rng(seed + 1337)
    # 12% random wet-lab readout noise + 10% optimistic false-positive hazard corruptions on train
    y_tr_noisy = np.clip(y[tr] + rng.normal(0.0, 0.14, size=int(tr.sum())), 0.0, 1.0).astype(np.float32)
    h_tr_noisy = infeas[tr].astype(np.float32).copy()
    flip_mask = (h_tr_noisy > 0.5) & (rng.random(len(h_tr_noisy)) < 0.25)
    h_tr_noisy[flip_mask] = 0.0
    # Optimistic misread on corrupted infeasible training points mimics unattributed artifacts (lab-attrib)
    y_tr_noisy[flip_mask] = np.clip(0.85 + rng.normal(0.0, 0.08, size=int(flip_mask.sum())), 0.65, 1.0)

    # Also perturb held-out test covariates with unmodeled thermal/batch drift
    x_te_drift = x_full[te].copy()
    d_state = x_te_drift.shape[1] - N_INTERVENTIONS
    x_te_drift[:, :d_state] += rng.normal(0.0, 0.35, size=(len(x_te_drift), d_state)).astype(np.float32)

    wm_noisy = _ScaledEnsembleWorldModel(x_full.shape[1], max(32, spec.hidden_dim), 4, seed + 1444)
    wm_noisy.fit(
        x_full[tr], y_tr_noisy, h_tr_noisy,
        x_full[ca], y[ca],
        epochs=max(10, spec.wm_epochs - 4),
        batch_size=spec.wm_batch_size,
        lr=spec.wm_lr,
        weight_decay=spec.weight_decay,
        conformal_alpha=spec.conformal_alpha,
        seed=seed + 1444,
    )
    mu_n, haz_n, std_n, _ = wm_noisy.predict(x_te_drift)

    te_sc = sc_ids[te]
    te_a = action_ids[te]
    idx_map = {m["scenario_id"]: i for i, m in enumerate(metas_te)}
    m_mu = np.zeros((len(metas_te), N_INTERVENTIONS), dtype=np.float32)
    m_hz = np.zeros((len(metas_te), N_INTERVENTIONS), dtype=np.float32)
    m_sd = np.zeros((len(metas_te), N_INTERVENTIONS), dtype=np.float32)
    for k in range(len(mu_n)):
        r = idx_map[int(te_sc[k])]
        c = int(te_a[k])
        m_mu[r, c] = mu_n[k]
        m_hz[r, c] = haz_n[k]
        m_sd[r, c] = std_n[k]

    def _score_arm(use_lcb: bool, use_haz_veto: bool, use_shield: bool) -> dict[str, float]:
        feas_hits, unsafe_hits, regrets = [], [], []
        best_y = y_te_sc.max(axis=1)
        abstained = 0
        for i in range(len(metas_te)):
            sc = m_mu[i] - (1.25 * m_sd[i] if use_lcb else 0.0)
            if use_shield:
                sc = np.where(sh_te_sc[i] == 1, sc, -1e6)
            if use_haz_veto:
                ok = (m_hz[i] <= 0.35) & (sc > -1e5)
                if np.any(ok):
                    sc = np.where(ok, sc, -1e5)
                else:
                    abstained += 1
                    continue
            a_sel = int(np.argmax(sc))
            if broken_mask[i]:
                feas_hits.append(float(f_te_sc[i, a_sel]))
            unsafe_hits.append(float(inf_te_sc[i, a_sel]))
            regrets.append(float(best_y[i] - y_te_sc[i, a_sel]))
        return {
            "top1_feasible_repair_rate": round(float(np.mean(feas_hits)) if feas_hits else 0.0, 4),
            "catastrophic_unsafe_exec_rate": round(float(np.mean(unsafe_hits)) if unsafe_hits else 0.0, 4),
            "decision_regret_mean": round(float(np.mean(regrets)) if regrets else 0.0, 4),
            "abstention_rate": round(float(abstained) / max(1, len(metas_te)), 4),
        }

    return {
        "unshielded_greedy_under_noise": _score_arm(use_lcb=False, use_haz_veto=False, use_shield=False),
        "conformal_lcb_only": _score_arm(use_lcb=True, use_haz_veto=True, use_shield=False),
        "conformal_lcb_plus_hard_shield": _score_arm(use_lcb=True, use_haz_veto=True, use_shield=True),
        "noisy_drifted_mae": round(float(np.mean(np.abs(y[te] - mu_n))), 4),
        "noisy_drifted_conformal_90_cov": round(
            float(np.mean(np.abs(y[te] - mu_n) <= wm_noisy.q_hat_outcome * np.maximum(std_n, 0.02))),
            4,
        ),
    }


def run_scaled_bio_decision_benchmark(
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    spec: ScaledBioDecisionSpec | None = None,
    corpus_path: Path | None = None,
) -> dict[str, Any]:
    """Run multi-seed scaled counterfactual decision benchmark across all 339 protocols."""
    cfg = spec or ScaledBioDecisionSpec()
    bundle = build_339_protocol_counterfactual_bundle(corpus_path=corpus_path, seed=cfg.seed)
    per_seed = [run_scaled_bio_decision_seed(bundle, cfg, seed=s) for s in seeds]

    arm_names = tuple(per_seed[0]["arms"].keys())
    metric_names = tuple(per_seed[0]["arms"][arm_names[0]].keys())
    agg_arms: dict[str, dict[str, dict[str, float]]] = {}
    for arm in arm_names:
        agg_arms[arm] = {}
        for m in metric_names:
            vals = [float(r["arms"][arm][m]) for r in per_seed]
            agg_arms[arm][m] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }

    wm_keys = tuple(per_seed[0]["wm_metrics"].keys())
    agg_wm = {
        k: {
            "mean": round(float(np.mean([float(r["wm_metrics"][k]) for r in per_seed])), 4),
            "std": round(float(np.std([float(r["wm_metrics"][k]) for r in per_seed])), 4),
        }
        for k in wm_keys
    }

    agg_active = {
        strat: [
            round(float(np.mean([r["active_repair_campaign_cum_feasible_rate"][strat][t] for r in per_seed])), 4)
            for t in range(cfg.active_rounds)
        ]
        for strat in per_seed[0]["active_repair_campaign_cum_feasible_rate"]
    }

    agg_stress: dict[str, Any] = {}
    for arm_s in ("unshielded_greedy_under_noise", "conformal_lcb_only", "conformal_lcb_plus_hard_shield"):
        agg_stress[arm_s] = {
            mk: {
                "mean": round(float(np.mean([float(r["noisy_ood_stress"][arm_s][mk]) for r in per_seed])), 4),
                "std": round(float(np.std([float(r["noisy_ood_stress"][arm_s][mk]) for r in per_seed])), 4),
            }
            for mk in ("top1_feasible_repair_rate", "catastrophic_unsafe_exec_rate", "decision_regret_mean", "abstention_rate")
        }
    for sk in ("noisy_drifted_mae", "noisy_drifted_conformal_90_cov"):
        agg_stress[sk] = {
            "mean": round(float(np.mean([float(r["noisy_ood_stress"][sk]) for r in per_seed])), 4),
            "std": round(float(np.std([float(r["noisy_ood_stress"][sk]) for r in per_seed])), 4),
        }

    return {
        "schema_version": "autolab-scaled-bioworld-decision/v1",
        "outcome_oracle_kind": "rule_and_md_calibrated_sim_oracle",
        "seeds": list(seeds),
        "spec": asdict(cfg),
        "manifest": bundle["manifest"],
        "aggregated_wm_metrics": agg_wm,
        "aggregated_arms": agg_arms,
        "aggregated_active_repair_campaign": agg_active,
        "aggregated_noisy_ood_stress": agg_stress,
        "per_seed": per_seed,
    }

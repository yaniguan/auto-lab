"""Immutable specifications, strict Leave-Group-Out (LOAO) data loading, train-only
robust normalization, and 4-part evaluation report builders for Auto-Lab JEPA World Models.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from autolab.catalog import REPO_ROOT

D_STATE_DEFAULT = 24
D_ACTION_DEFAULT = 12

ACTION_TYPE_NAMES: tuple[str, ...] = (
    "transfer",        # 0: liquid transfer / dispense / add
    "mix_agitate",     # 1: pipette mix / vortex / stir / shake
    "incubate_heat",   # 2: thermal incubation / thermocycle / chill
    "separate_spin",   # 3: centrifuge / wash / decant / filter
    "seal_interlock",  # 4: seal / cap / throttle / safety hold
    "manip_se3",       # 5: SE(3) robot arm / gripper / pour motion
    "doe_formulate",   # 6: catalyst / solvent / scaffold DOE perturbation
    "patch_repair",    # 7: protocol precondition / parameter repair edit
)

STATE_BLOCK_SLICES: dict[str, tuple[int, int]] = {
    "thermodynamic_volume": (0, 6),
    "stoichiometry_scaffold": (6, 12),
    "kinetic_shear": (12, 18),
    "epistemic_context": (18, 24),
}

VALID_REGULARIZERS: frozenset[str] = frozenset({"sigreg", "vicreg", "sigreg+vicreg"})
VALID_BACKENDS: frozenset[str] = frozenset({"auto", "torch", "numpy"})


@dataclass(frozen=True)
class WorldModelSpec:
    """Immutable configuration for Multi-Scale Masked LabWorldJEPA & AC-JEPA dynamics."""

    d_state: int = D_STATE_DEFAULT
    d_action: int = D_ACTION_DEFAULT
    n_action_types: int = len(ACTION_TYPE_NAMES)
    n_platforms: int = 16
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    batch_size: int = 64
    epochs: int = 28
    lr: float = 2.2e-3
    weight_decay: float = 1.0e-4
    ema_tau: float = 0.99
    mask_ratio: float = 0.40
    unroll_horizon: int = 2
    regularizer: str = "sigreg+vicreg"
    reg_weight: float = 0.22
    sigreg_slices: int = 48
    vicreg_gamma: float = 1.0
    use_rank_encoding: bool = True
    use_batch_metatoken: bool = True
    enable_dynamics: bool = True
    backend: str = "auto"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.d_state < 4:
            raise ValueError(f"d_state must be >= 4, got {self.d_state}")
        if self.d_action < 2:
            raise ValueError(f"d_action must be >= 2, got {self.d_action}")
        if self.n_action_types < 2:
            raise ValueError(f"n_action_types must be >= 2, got {self.n_action_types}")
        if self.n_platforms < 1:
            raise ValueError(f"n_platforms must be >= 1, got {self.n_platforms}")
        if self.d_model < 8 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be >= 8 and divisible by n_heads ({self.n_heads})"
            )
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.batch_size < 4:
            raise ValueError(f"batch_size must be >= 4, got {self.batch_size}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if not (0.0 < self.ema_tau < 1.0):
            raise ValueError(f"ema_tau must be in (0, 1), got {self.ema_tau}")
        if not (0.0 < self.mask_ratio < 1.0):
            raise ValueError(f"mask_ratio must be in (0, 1), got {self.mask_ratio}")
        if self.unroll_horizon < 1:
            raise ValueError(f"unroll_horizon must be >= 1, got {self.unroll_horizon}")
        if self.regularizer not in VALID_REGULARIZERS:
            raise ValueError(
                f"regularizer must be one of {sorted(VALID_REGULARIZERS)}, got {self.regularizer!r}"
            )
        if self.backend not in VALID_BACKENDS:
            raise ValueError(f"backend must be one of {sorted(VALID_BACKENDS)}, got {self.backend!r}")


@dataclass(frozen=True)
class CounterfactualSpec:
    """Immutable configuration for Sliced-W2 virtual DOE & Dual Null Control benchmarking."""

    n_projections: int = 64
    active_scale: float = 1.65
    action_type_shift: int = 2
    inert_jitter_std: float = 0.01
    spectator_cols: tuple[int, ...] = (6, 7, 10, 11)
    min_dual_null_snr: float = 1.5
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_projections < 8:
            raise ValueError(f"n_projections must be >= 8, got {self.n_projections}")
        if self.active_scale <= 0.0:
            raise ValueError(f"active_scale must be > 0, got {self.active_scale}")
        if self.inert_jitter_std < 0.0 or self.inert_jitter_std >= 0.5:
            raise ValueError(f"inert_jitter_std must be in [0, 0.5), got {self.inert_jitter_std}")
        if self.min_dual_null_snr <= 1.0:
            raise ValueError(f"min_dual_null_snr must be > 1.0, got {self.min_dual_null_snr}")


@dataclass(frozen=True)
class IntentPlannerSpec:
    """Immutable configuration for Inverse-Dynamics + Latent CEM + Conformal + Safety Shield."""

    cem_candidates: int = 64
    cem_iters: int = 3
    cem_elite_frac: float = 0.20
    planning_horizon: int = 1
    init_action_std: float = 0.35
    uncertainty_weight: float = 0.12
    prior_reg_weight: float = 0.03
    conformal_alpha: float = 0.10
    conformal_ood_penalty: float = 8.0
    shield_violation_penalty: float = 100.0
    use_safety_shield: bool = True
    max_well_vol_ul: float = 2500.0
    max_unsealed_temp_c: float = 80.0
    max_shear_rate_s_inv: float = 850.0
    max_se3_accel_l1: float = 2.60
    seed: int = 0

    def __post_init__(self) -> None:
        if self.cem_candidates < 4:
            raise ValueError(f"cem_candidates must be >= 4, got {self.cem_candidates}")
        if self.cem_iters < 1:
            raise ValueError(f"cem_iters must be >= 1, got {self.cem_iters}")
        if not (0.0 < self.cem_elite_frac <= 0.5):
            raise ValueError(f"cem_elite_frac must be in (0, 0.5], got {self.cem_elite_frac}")
        if self.planning_horizon < 1:
            raise ValueError(f"planning_horizon must be >= 1, got {self.planning_horizon}")
        if not (0.0 < self.conformal_alpha < 1.0):
            raise ValueError(f"conformal_alpha must be in (0, 1), got {self.conformal_alpha}")
        if self.max_well_vol_ul <= 0.0:
            raise ValueError("max_well_vol_ul must be > 0")
        if self.max_shear_rate_s_inv <= 0.0:
            raise ValueError("max_shear_rate_s_inv must be > 0")
        if self.max_se3_accel_l1 <= 0.0:
            raise ValueError("max_se3_accel_l1 must be > 0")


class TrainOnlyRobustScaler:
    """IQR outlier clipper + robust z-score scaler fitted strictly on the train split (split_id == 0)."""

    def __init__(self, iqr_multiplier: float = 3.0, min_scale: float = 1.0e-3) -> None:
        if iqr_multiplier <= 0.0:
            raise ValueError("iqr_multiplier must be > 0")
        self.iqr_multiplier = float(iqr_multiplier)
        self.min_scale = float(min_scale)
        self._clip_lo: np.ndarray | None = None
        self._clip_hi: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._mean is not None and self._std is not None

    @property
    def clip_lo_(self) -> np.ndarray:
        if self._clip_lo is None:
            raise RuntimeError("TrainOnlyRobustScaler is not fitted")
        return self._clip_lo.copy()

    @property
    def clip_hi_(self) -> np.ndarray:
        if self._clip_hi is None:
            raise RuntimeError("TrainOnlyRobustScaler is not fitted")
        return self._clip_hi.copy()

    @property
    def mean_(self) -> np.ndarray:
        if self._mean is None:
            raise RuntimeError("TrainOnlyRobustScaler is not fitted")
        return self._mean.copy()

    @property
    def std_(self) -> np.ndarray:
        if self._std is None:
            raise RuntimeError("TrainOnlyRobustScaler is not fitted")
        return self._std.copy()

    def fit(self, x_all: np.ndarray, split_ids: np.ndarray) -> TrainOnlyRobustScaler:
        if self.is_fitted:
            raise RuntimeError("TrainOnlyRobustScaler is immutable once fitted on train split")
        arr = np.asarray(x_all, dtype=np.float64)
        splits = np.asarray(split_ids, dtype=np.int64)
        if arr.ndim != 2 or len(arr) != len(splits):
            raise ValueError("x_all must be 2D and match split_ids length")
        train_mask = splits == 0
        if int(train_mask.sum()) < 4:
            raise ValueError("Train split must contain at least 4 samples for fitting")
        x_tr = arr[train_mask]
        q25 = np.percentile(x_tr, 25.0, axis=0)
        q75 = np.percentile(x_tr, 75.0, axis=0)
        iqr = np.maximum(q75 - q25, self.min_scale)
        clip_lo = q25 - self.iqr_multiplier * iqr
        clip_hi = q75 + self.iqr_multiplier * iqr
        x_tr_clipped = np.clip(x_tr, clip_lo, clip_hi)
        mean = x_tr_clipped.mean(axis=0)
        std = np.maximum(x_tr_clipped.std(axis=0), self.min_scale)

        self._clip_lo = clip_lo.astype(np.float32)
        self._clip_hi = clip_hi.astype(np.float32)
        self._mean = mean.astype(np.float32)
        self._std = std.astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._clip_lo is None or self._clip_hi is None:
            raise RuntimeError("TrainOnlyRobustScaler must be fitted before transform")
        arr = np.asarray(x, dtype=np.float32)
        clipped = np.clip(arr, self._clip_lo, self._clip_hi)
        return ((clipped - self._mean) / self._std).astype(np.float32)

    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("TrainOnlyRobustScaler must be fitted before inverse_transform")
        arr = np.asarray(x_norm, dtype=np.float32)
        return (arr * self._std + self._mean).astype(np.float32)


def assign_loao_split(group_id: str, train_pct: int = 66, calib_pct: int = 17) -> str:
    """Deterministic SHA-256 hash partition by group_id into train / calib / test."""
    bucket = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < train_pct:
        return "train"
    if bucket < train_pct + calib_pct:
        return "calib"
    return "test"


def verify_zero_group_overlap(group_ids: np.ndarray, split_ids: np.ndarray) -> dict[str, int]:
    """Verify strict Leave-Group-Out (LOAO) disjointness across train (0), calib (1), and test (2)."""
    g_arr = np.asarray(group_ids)
    s_arr = np.asarray(split_ids, dtype=np.int64)
    g_train = {str(g) for g in g_arr[s_arr == 0]}
    g_calib = {str(g) for g in g_arr[s_arr == 1]}
    g_test = {str(g) for g in g_arr[s_arr == 2]}
    if g_train & g_calib:
        raise ValueError(f"Group leakage between train and calib: {sorted(g_train & g_calib)[:5]}")
    if g_train & g_test:
        raise ValueError(f"Group leakage between train and test: {sorted(g_train & g_test)[:5]}")
    if g_calib & g_test:
        raise ValueError(f"Group leakage between calib and test: {sorted(g_calib & g_test)[:5]}")
    return {
        "train_groups": len(g_train),
        "calib_groups": len(g_calib),
        "test_groups": len(g_test),
    }


@dataclass(frozen=True)
class WorldModelTrajectoryBundle:
    """Zero-leakage multi-domain trajectory bundle normalized strictly on the train split."""

    states: np.ndarray
    raw_states: np.ndarray
    actions_norm: np.ndarray
    raw_actions: np.ndarray
    action_types: np.ndarray
    next_states: np.ndarray
    goal_states: np.ndarray
    targets: np.ndarray
    platform_ids: np.ndarray
    domain_ids: np.ndarray
    split_ids: np.ndarray
    step_idxs: np.ndarray
    group_ids: np.ndarray
    domains: tuple[str, ...]
    state_scaler: TrainOnlyRobustScaler
    action_scaler: TrainOnlyRobustScaler
    manifest: dict[str, Any]


def _smiles_scaffold_key(smiles: str) -> str:
    s = smiles.strip()
    rings = len(re.findall(r"[0-9]", s)) // 2
    arom = sum(1 for c in s if c in "cnosp")
    hal = sum(1 for tok in ("Cl", "Br", "F", "I") if tok in s)
    n_cnt = s.upper().count("N")
    o_cnt = s.upper().count("O")
    s_cnt = s.upper().count("S")
    return f"scaf_r{rings}_a{arom // 2}_h{hal}_n{n_cnt}_o{o_cnt}_s{s_cnt}"


def _smiles_features(smiles: str) -> list[float]:
    s = smiles.strip()
    length = float(len(s))
    c_cnt = float(max(0, s.upper().count("C") - s.count("Cl")))
    n_cnt = float(s.upper().count("N"))
    o_cnt = float(s.upper().count("O"))
    s_cnt = float(s.upper().count("S"))
    f_cnt = float(s.count("F"))
    cl_cnt = float(s.count("Cl"))
    br_cnt = float(s.count("Br"))
    i_cnt = float(s.count("I"))
    rings = float(len(re.findall(r"[0-9]", s)) // 2)
    arom = float(sum(1 for c in s if c in "cnosp"))
    branches = float(s.count("("))
    double_b = float(s.count("="))
    triple_b = float(s.count("#"))
    charges = float(s.count("+") + s.count("-"))
    hetero_ratio = (n_cnt + o_cnt + s_cnt) / max(1.0, c_cnt + 1.0)
    return [
        length / 40.0,
        c_cnt / 15.0,
        n_cnt / 5.0,
        o_cnt / 5.0,
        s_cnt / 3.0,
        f_cnt / 3.0,
        cl_cnt / 3.0,
        br_cnt / 2.0,
        i_cnt / 2.0,
        rings / 4.0,
        arom / 12.0,
        branches / 5.0,
        double_b / 4.0,
        triple_b / 2.0,
        charges / 2.0,
        hetero_ratio,
    ]


def _parse_step_text_to_action(text: str) -> tuple[int, list[float], float]:
    low = text.lower()
    if any(k in low for k in ("centrifug", "spin", "decant", "filter", "wash", "pellet")):
        atype = 3
    elif any(k in low for k in ("seal", "cap", "cover", "quench", "stop")):
        atype = 4
    elif any(k in low for k in ("incubat", "heat", "boil", "cool", "chill", "ice", "overnight", "thermocyc", "dry")):
        atype = 2
    elif any(k in low for k in ("mix", "vortex", "stir", "shake", "resuspend", "agitat", "invert")):
        atype = 1
    else:
        atype = 0

    vol_ul = 0.0
    m_vol = re.search(r"(\d+(?:\.\d+)?)\s*(ul|µl|ml|nl|l)\b", low)
    if m_vol:
        val = float(m_vol.group(1))
        unit = m_vol.group(2)
        if unit == "ml":
            vol_ul = val * 1000.0
        elif unit == "nl":
            vol_ul = val * 0.001
        elif unit == "l":
            vol_ul = val * 1.0e6
        else:
            vol_ul = val

    temp_c = 22.0
    if "ice" in low or "4°c" in low or "4 c" in low or "cold room" in low:
        temp_c = 4.0
    elif "-80" in low:
        temp_c = -80.0
    elif "-20" in low:
        temp_c = -20.0
    else:
        m_temp = re.search(r"(-?\d+(?:\.\d+)?)\s*°?\s*c\b", low)
        if m_temp:
            t_cand = float(m_temp.group(1))
            if -100.0 <= t_cand <= 250.0:
                temp_c = t_cand

    dur_s = 30.0
    if "overnight" in low:
        dur_s = 46800.0
    elif "immediately" in low or "quickly" in low:
        dur_s = 5.0
    elif "briefly" in low:
        dur_s = 45.0
    else:
        m_dur = re.search(r"(\d+(?:\.\d+)?)\s*(sec|s|min|m|hr|h|hour|hours|minutes|seconds)\b", low)
        if m_dur:
            val = float(m_dur.group(1))
            unit = m_dur.group(2)
            if unit.startswith("h"):
                dur_s = val * 3600.0
            elif unit.startswith("m"):
                dur_s = val * 60.0
            else:
                dur_s = val

    shear = 120.0
    if ("vigor" in low or "vortex" in low or "homogeniz" in low) and "not vortex" not in low:
        shear = 1500.0
    elif "gentl" in low or "invert" in low or "dropwise" in low or "not vortex" in low:
        shear = 95.0
    elif "well" in low or "thorough" in low or "completely" in low:
        shear = 420.0

    m_rpm = re.search(r"(\d[\d,]*)\s*(?:rpm|x\s*g)\b", low)
    rpm = float(m_rpm.group(1).replace(",", "")) if m_rpm else 0.0
    is_fuzzy = 1.0 if any(k in low for k in ("overnight", "room temp", "briefly", "gently", "until", "up to")) else 0.0
    needs_sensor = 1.0 if ("until" in low or "appear" in low or "od600" in low) else 0.0

    vec = [
        float(atype) / 7.0,
        math.log1p(max(0.0, vol_ul)),
        (temp_c + 80.0) / 200.0,
        math.log1p(max(0.0, dur_s)),
        math.log1p(max(0.0, shear)),
        math.log1p(max(0.0, rpm)),
        is_fuzzy,
        needs_sensor,
        1.0 if atype == 0 else 0.0,
        1.0 if atype == 1 else 0.0,
        1.0 if atype == 2 else 0.0,
        1.0 if atype in (3, 4) else 0.0,
    ]
    hazard = 1.0 if ((temp_c >= 80.0 and atype != 4) or shear >= 1200.0 or vol_ul > 2500.0) else 0.0
    return atype, vec, hazard


def _structured_step_to_action(step: dict[str, Any]) -> tuple[int, list[float], float]:
    op = str(step.get("type") or step.get("op") or step.get("action") or "transfer").lower()
    if op in ("mix", "vortex", "agitate", "stir"):
        atype = 1
    elif op in ("incubate", "heat", "thermocycle", "chill"):
        atype = 2
    elif op in ("centrifuge", "spin", "wash", "separate", "read", "measure"):
        atype = 3
    elif op in ("seal", "cap", "lid", "quench"):
        atype = 4
    else:
        atype = 0

    vol = float(step.get("volume") or step.get("volume_ul") or 0.0)
    unit = str(step.get("unit") or "uL").lower()
    if unit == "ml":
        vol *= 1000.0
    elif unit == "nl":
        vol *= 0.001

    temp_c = float(step.get("temperature") or step.get("temp_c") or 22.0)
    raw_t = float(step.get("time") or step.get("duration") or step.get("duration_s") or 20.0)
    t_unit = str(step.get("time_unit") or "s").lower()
    if t_unit.startswith("h"):
        dur_s = raw_t * 3600.0
    elif t_unit.startswith("m"):
        dur_s = raw_t * 60.0
    else:
        dur_s = raw_t

    cycles = float(step.get("cycles") or (4.0 if atype == 1 else 0.0))
    shear = 80.0 + 75.0 * cycles if atype == 1 else 60.0
    rpm = float(step.get("rpm") or (3000.0 if "centrifug" in op or "spin" in op else 0.0))
    needs_sensor = 1.0 if op in ("read", "measure") else 0.0

    vec = [
        float(atype) / 7.0,
        math.log1p(max(0.0, vol)),
        (temp_c + 80.0) / 200.0,
        math.log1p(max(0.0, dur_s)),
        math.log1p(max(0.0, shear)),
        math.log1p(max(0.0, rpm)),
        0.0,
        needs_sensor,
        1.0 if atype == 0 else 0.0,
        1.0 if atype == 1 else 0.0,
        1.0 if atype == 2 else 0.0,
        1.0 if atype in (3, 4) else 0.0,
    ]
    hazard = 1.0 if ((temp_c >= 80.0 and atype != 4) or shear > 850.0 or vol > 2500.0) else 0.0
    return atype, vec, hazard


def _roll_protocol_steps(
    parsed_steps: list[tuple[int, list[float], float]],
    group_id: str,
    platform_id: int,
) -> list[dict[str, Any]]:
    if len(parsed_steps) < 2:
        return []
    cum_vol = 150.0
    temp_c = 22.0
    cum_time = 0.0
    sealed = 0.0
    homog = 0.15
    fuzzy_slack = 0.0
    step_states: list[list[float]] = []

    n_steps = len(parsed_steps)
    for s_i, (atype, avec, haz) in enumerate(parsed_steps):
        vol_delta = math.expm1(avec[1])
        step_temp = avec[2] * 200.0 - 80.0
        step_dur = math.expm1(avec[3])
        step_shear = math.expm1(avec[4])
        evap = (0.0004 * step_dur * max(0.2, (step_temp + 10.0) / 37.0)) if (sealed < 0.5 and atype == 2) else 0.0
        st = [
            math.log1p(max(0.0, cum_vol)),
            (temp_c + 80.0) / 200.0,
            math.log1p(max(0.0, cum_time)),
            sealed,
            homog,
            math.log1p(max(0.0, fuzzy_slack)),
            min(1.0, cum_vol / 1500.0),
            max(0.0, 1.0 - evap / max(1.0, cum_vol)),
            float(s_i) / max(1.0, float(n_steps)),
            float(n_steps - s_i) / max(1.0, float(n_steps)),
            avec[6],
            avec[7],
            math.log1p(vol_delta),
            (step_temp - temp_c) / 100.0,
            math.log1p(step_shear),
            avec[5],
            haz,
            float(atype) / 7.0,
            float(atype == 0),
            float(atype == 1),
            float(atype == 2),
            float(atype == 3),
            float(atype == 4),
            1.0,
        ]
        step_states.append(st[:D_STATE_DEFAULT])

        if atype == 0:
            cum_vol = max(5.0, cum_vol + vol_delta)
        elif atype == 1:
            homog = min(1.0, homog + 0.28)
        elif atype == 2:
            temp_c = step_temp
            cum_vol = max(2.0, cum_vol - evap)
            if avec[6] > 0.5:
                fuzzy_slack += 0.5 * step_dur
        elif atype == 3:
            cum_vol = max(10.0, 0.55 * cum_vol)
        elif atype == 4:
            sealed = 1.0
        cum_time += step_dur

    terminal = list(step_states[-1])
    terminal[0] = math.log1p(max(0.0, cum_vol))
    terminal[1] = (temp_c + 80.0) / 200.0
    terminal[2] = math.log1p(max(0.0, cum_time))
    terminal[3] = sealed
    terminal[4] = homog
    step_states.append(terminal)

    out: list[dict[str, Any]] = []
    for i, (atype, avec, haz) in enumerate(parsed_steps):
        nxt = step_states[i + 1]
        target_y = 0.45 * nxt[0] + 1.8 * nxt[4] + 0.25 * nxt[2] - 0.8 * haz
        out.append(
            {
                "domain": "protocol_corpora",
                "group_id": group_id,
                "platform_id": platform_id,
                "step_idx": i,
                "state": step_states[i],
                "action_type": atype,
                "action_vec": avec[:D_ACTION_DEFAULT],
                "next_state": nxt,
                "goal_state": step_states[-1],
                "target_scalar": float(target_y),
            }
        )
    return out


def _load_protocol_transitions(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. WLP & Open Protocols.io JSONL step corpora
    jsonl_corpora = [
        (root / "tests" / "protocol" / "samples" / "wlp" / "records.jsonl", "wlp", 0),
        (root / "tests" / "protocol" / "samples" / "protocols_io_open" / "records.jsonl", "pio", 1),
    ]
    for path, prefix, plat_id in jsonl_corpora:
        if not path.is_file():
            continue
        by_parent: dict[str, list[tuple[int, str]]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("kind") == "protocol_step":
                pid = str(rec.get("parent_id") or rec.get("native_id") or "p0")
                idx = int(rec.get("payload", {}).get("index") or 0)
                by_parent.setdefault(pid, []).append((idx, str(rec.get("text") or "")))
        for pid, steps in sorted(by_parent.items()):
            steps.sort(key=lambda pair: pair[0])
            parsed = [_parse_step_text_to_action(txt) for _, txt in steps if txt.strip()]
            rows.extend(_roll_protocol_steps(parsed, f"{prefix}_{pid}", plat_id))

    # 2. 24 real digital-twin assay protocols in examples/twins/*.json
    twins_dir = root / "examples" / "twins"
    if twins_dir.is_dir():
        for twin_path in sorted(twins_dir.glob("*.json")):
            data = json.loads(twin_path.read_text(encoding="utf-8"))
            step_list = data if isinstance(data, list) else data.get("steps", [])
            if isinstance(step_list, list) and len(step_list) >= 3:
                parsed = [_structured_step_to_action(s) for s in step_list if isinstance(s, dict)]
                rows.extend(_roll_protocol_steps(parsed, f"twin_{twin_path.stem}", 2))

    # 3. Rehearsal & Twinstep protocol JSONs
    reh_dir = root / "examples" / "rehearsal"
    if reh_dir.is_dir():
        for reh_path in sorted(reh_dir.glob("*.json")):
            data = json.loads(reh_path.read_text(encoding="utf-8"))
            step_list = data.get("steps", data) if isinstance(data, dict) else data
            if isinstance(step_list, list) and len(step_list) >= 2:
                parsed = [_structured_step_to_action(s) for s in step_list if isinstance(s, dict)]
                rows.extend(_roll_protocol_steps(parsed, f"reh_{reh_path.stem}", 3))

    ts_jsonl = root / "tests" / "rehearsal" / "fixtures" / "twinstep_twins.jsonl"
    if ts_jsonl.is_file():
        for line in ts_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            step_list = rec.get("steps", [])
            if isinstance(step_list, list) and len(step_list) >= 2:
                parsed = [_structured_step_to_action(s) for s in step_list if isinstance(s, dict)]
                rows.extend(_roll_protocol_steps(parsed, f"tstep_{rec.get('id', '0')}", 4))

    return rows


def _load_chemistry_doe_transitions(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. Delaney ESOL (1,128 real compounds) grouped by molecular scaffold key (strict LOAO)
    esol_path = root / "autolab" / "decision" / "design" / "resources" / "delaney-processed.csv"
    if esol_path.is_file():
        with esol_path.open("r", encoding="utf-8", newline="") as fh:
            esol_rows = list(csv.DictReader(fh))
        by_scaf: dict[str, list[tuple[list[float], float]]] = {}
        for rec in esol_rows:
            smi = (rec.get("smiles") or "").strip()
            y_str = rec.get("measured log solubility in mols per litre")
            if not smi or y_str is None:
                continue
            y_val = float(y_str)
            scaf = _smiles_scaffold_key(smi)
            s_feats = _smiles_features(smi)
            mw = float(rec.get("Molecular Weight") or 200.0) / 300.0
            psa = float(rec.get("Polar Surface Area") or 40.0) / 100.0
            rot = float(rec.get("Number of Rotatable Bonds") or 2.0) / 10.0
            hbd = float(rec.get("Number of H-Bond Donors") or 1.0) / 5.0
            rings = float(rec.get("Number of Rings") or 1.0) / 4.0
            mdeg = float(rec.get("Minimum Degree") or 1.0) / 3.0
            # Pure structural state vector (strictly zero target y leakage!)
            state_vec = (s_feats + [mw, psa, rot, hbd, rings, mdeg, mw * psa, rot / max(1.0, rings + 1.0)])[
                :D_STATE_DEFAULT
            ]
            by_scaf.setdefault(scaf, []).append((state_vec, y_val))

        for scaf, items in sorted(by_scaf.items()):
            if len(items) < 2:
                continue
            items.sort(key=lambda pair: pair[1])
            s_goal, _ = items[-1]
            for i in range(min(len(items) - 1, 7)):
                s_cur, _ = items[i]
                s_nxt, y_nxt = items[i + 1]
                delta = [math.tanh((s_nxt[j] - s_cur[j]) * 2.5) for j in range(10)]
                avec = [6.0 / 7.0] + delta + [1.0]
                rows.append(
                    {
                        "domain": "sdl_chemistry_doe",
                        "group_id": f"esol_{scaf}",
                        "platform_id": 5,
                        "step_idx": i,
                        "state": s_cur,
                        "action_type": 6,
                        "action_vec": avec[:D_ACTION_DEFAULT],
                        "next_state": s_nxt,
                        "goal_state": s_goal,
                        "target_scalar": float(y_nxt),
                    }
                )

    # 2. FreeSolv hydration free-energy molecules (642 real compounds) under scaffold LOAO
    fs_path = root / "autolab" / "decision" / "design" / "resources" / "freesolv_minimal.csv"
    if fs_path.is_file():
        with fs_path.open("r", encoding="utf-8", newline="") as fh:
            fs_rows = list(csv.DictReader(fh))
        by_scaf_fs: dict[str, list[tuple[list[float], float]]] = {}
        for rec in fs_rows:
            smi = (rec.get("smiles") or "").strip()
            y_str = rec.get("expt")
            if not smi or y_str is None:
                continue
            y_val = float(y_str) / 5.0
            scaf = _smiles_scaffold_key(smi)
            s_feats = _smiles_features(smi)
            heavy_est = float(len(re.findall(r"[BCNOPSFI]|Cl|Br", smi))) / 15.0
            polar_est = (s_feats[2] + s_feats[3] + s_feats[4]) * 0.5
            state_vec = (
                s_feats
                + [
                    heavy_est,
                    polar_est,
                    s_feats[11],
                    s_feats[2] + s_feats[3],
                    s_feats[9],
                    1.0,
                    heavy_est * polar_est,
                    s_feats[12],
                ]
            )[:D_STATE_DEFAULT]
            by_scaf_fs.setdefault(scaf, []).append((state_vec, y_val))

        for scaf, items in sorted(by_scaf_fs.items()):
            if len(items) < 2:
                continue
            items.sort(key=lambda pair: pair[1])
            s_goal, _ = items[-1]
            for i in range(min(len(items) - 1, 6)):
                s_cur, _ = items[i]
                s_nxt, y_nxt = items[i + 1]
                delta = [math.tanh((s_nxt[j] - s_cur[j]) * 2.5) for j in range(10)]
                avec = [6.0 / 7.0] + delta + [1.0]
                rows.append(
                    {
                        "domain": "sdl_chemistry_doe",
                        "group_id": f"fsolv_{scaf}",
                        "platform_id": 6,
                        "step_idx": i,
                        "state": s_cur,
                        "action_type": 6,
                        "action_vec": avec[:D_ACTION_DEFAULT],
                        "next_state": s_nxt,
                        "goal_state": s_goal,
                        "target_scalar": float(y_nxt),
                    }
                )

    return rows


def _load_embodied_motion_transitions(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fixtures = [
        (root / "tests" / "motion" / "fixtures" / "droid_franka_ep0_15.json", "droid", 7, 5, 1),
        (root / "tests" / "motion" / "fixtures" / "autobio_pipette_mujoco_ep0_100.json", "autobio", 8, 8, 2),
    ]
    for path, prefix, plat_id, seg_len, gap_len in fixtures:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_rows = payload.get("rows", [])
        if not isinstance(raw_rows, list) or len(raw_rows) < 4:
            continue
        stride = seg_len + gap_len
        for seg_idx, start in enumerate(range(0, len(raw_rows) - 3, stride)):
            seg = raw_rows[start : start + seg_len]
            if len(seg) < 4:
                continue
            gid = f"manip_{prefix}_seg{seg_idx}"
            states: list[list[float]] = []
            acts: list[list[float]] = []
            for item in seg:
                obs: list[float] = []
                act: list[float] = []
                for key, val in item.items():
                    kl = key.lower()
                    if isinstance(val, list) and val and isinstance(val[0], (int, float)):
                        if "action" in kl:
                            act.extend(float(v) for v in val[:10])
                        else:
                            obs.extend(float(v) for v in val[:18])
                while len(obs) < D_STATE_DEFAULT:
                    obs.append(0.0)
                while len(act) < 10:
                    act.append(0.0)
                states.append([math.tanh(v / 4.0) for v in obs[:D_STATE_DEFAULT]])
                acts.append([5.0 / 7.0] + [math.tanh(v / 3.0) for v in act[:10]] + [1.0])
            s_goal = states[-1]
            for i in range(len(states) - 1):
                y_prog = -sum((states[i + 1][k] - s_goal[k]) ** 2 for k in range(8))
                rows.append(
                    {
                        "domain": "embodied_manipulation",
                        "group_id": gid,
                        "platform_id": plat_id,
                        "step_idx": i,
                        "state": states[i],
                        "action_type": 5,
                        "action_vec": acts[i][:D_ACTION_DEFAULT],
                        "next_state": states[i + 1],
                        "goal_state": s_goal,
                        "target_scalar": float(y_prog),
                    }
                )
    return rows


def load_autolab_real_world_model_bundle(repo_root: Path | None = None) -> WorldModelTrajectoryBundle:
    """Build a strict Leave-Group-Out (LOAO) trajectory bundle from repo-tracked real Auto-Lab datasets."""
    root = repo_root if repo_root is not None else REPO_ROOT
    all_rows = (
        _load_protocol_transitions(root)
        + _load_chemistry_doe_transitions(root)
        + _load_embodied_motion_transitions(root)
    )
    if len(all_rows) < 50:
        raise RuntimeError(f"Insufficient real trajectory transitions found under {root}: {len(all_rows)}")

    for r in all_rows:
        r["split"] = assign_loao_split(str(r["group_id"]))

    split_to_id = {"train": 0, "calib": 1, "test": 2}
    domains = tuple(sorted({str(r["domain"]) for r in all_rows}))
    domain_to_id = {d: i for i, d in enumerate(domains)}

    raw_states = np.asarray([r["state"] for r in all_rows], dtype=np.float32)
    raw_next = np.asarray([r["next_state"] for r in all_rows], dtype=np.float32)
    raw_goal = np.asarray([r["goal_state"] for r in all_rows], dtype=np.float32)
    raw_actions = np.asarray([r["action_vec"] for r in all_rows], dtype=np.float32)
    action_types = np.asarray([r["action_type"] for r in all_rows], dtype=np.int64)
    targets = np.asarray([r["target_scalar"] for r in all_rows], dtype=np.float32)
    platform_ids = np.asarray([r["platform_id"] for r in all_rows], dtype=np.int64)
    domain_ids = np.asarray([domain_to_id[str(r["domain"])] for r in all_rows], dtype=np.int64)
    split_ids = np.asarray([split_to_id[str(r["split"])] for r in all_rows], dtype=np.int64)
    step_idxs = np.asarray([r["step_idx"] for r in all_rows], dtype=np.int64)
    group_ids = np.asarray([str(r["group_id"]) for r in all_rows])

    group_summary = verify_zero_group_overlap(group_ids, split_ids)

    state_scaler = TrainOnlyRobustScaler(iqr_multiplier=3.0).fit(raw_states, split_ids)
    action_scaler = TrainOnlyRobustScaler(iqr_multiplier=4.0, min_scale=1.0e-2).fit(raw_actions, split_ids)

    states_norm = state_scaler.transform(raw_states)
    next_norm = state_scaler.transform(raw_next)
    goal_norm = state_scaler.transform(raw_goal)
    actions_norm = action_scaler.transform(raw_actions)

    manifest = {
        "total_transitions": int(len(all_rows)),
        "d_state": int(raw_states.shape[1]),
        "d_action": int(raw_actions.shape[1]),
        "n_action_types": len(ACTION_TYPE_NAMES),
        "n_platforms": int(platform_ids.max() + 1),
        "zero_group_overlap_verified": True,
        "groups": group_summary,
        "splits": {
            "train": int((split_ids == 0).sum()),
            "calib": int((split_ids == 1).sum()),
            "test": int((split_ids == 2).sum()),
        },
        "domains": {
            dom: {
                "total": int((domain_ids == d_i).sum()),
                "train": int(((domain_ids == d_i) & (split_ids == 0)).sum()),
                "calib": int(((domain_ids == d_i) & (split_ids == 1)).sum()),
                "test": int(((domain_ids == d_i) & (split_ids == 2)).sum()),
            }
            for d_i, dom in enumerate(domains)
        },
    }

    return WorldModelTrajectoryBundle(
        states=states_norm,
        raw_states=raw_states,
        actions_norm=actions_norm,
        raw_actions=raw_actions,
        action_types=action_types,
        next_states=next_norm,
        goal_states=goal_norm,
        targets=targets,
        platform_ids=platform_ids,
        domain_ids=domain_ids,
        split_ids=split_ids,
        step_idxs=step_idxs,
        group_ids=group_ids,
        domains=domains,
        state_scaler=state_scaler,
        action_scaler=action_scaler,
        manifest=manifest,
    )


def build_four_part_world_model_report(
    *,
    world_model_spec: WorldModelSpec,
    counterfactual_spec: CounterfactualSpec,
    planner_spec: IntentPlannerSpec,
    bundle_manifest: dict[str, Any],
    representation_metrics: dict[str, Any],
    dynamics_metrics: dict[str, Any],
    counterfactual_metrics: dict[str, Any],
    planner_metrics: dict[str, Any],
    baseline_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the standardized 4-part Sci-ML evaluation report with honesty verification."""
    if not bundle_manifest.get("zero_group_overlap_verified", False):
        raise ValueError("Cannot build 4-part report without verified zero_group_overlap_verified=True")
    for req_base in ("dumb_persistence", "classical_ridge_bc"):
        if req_base not in baseline_metrics:
            raise ValueError(f"Mandatory baseline {req_base!r} missing from baseline_metrics")

    return {
        "schema_version": "autolab-jepa-world-model/v1",
        "specs": {
            "world_model": asdict(world_model_spec),
            "counterfactual": asdict(counterfactual_spec),
            "intent_planner": asdict(planner_spec),
        },
        "honesty_audit": {
            "split_protocol": "strict_leave_group_out_loao",
            "zero_group_overlap_verified": True,
            "train_only_iqr_zscore_fitted": True,
            "inference_batch_metatoken_zeroed": bool(world_model_spec.use_batch_metatoken),
            "no_raw_observation_decoder": True,
            "dataset_manifest": bundle_manifest,
        },
        "part1_representation_and_anti_collapse": {
            "jepa_world_model": representation_metrics,
            "dumb_persistence": baseline_metrics["dumb_persistence"],
            "classical_ridge_bc": baseline_metrics["classical_ridge_bc"],
        },
        "part2_closed_loop_world_model_dynamics": dynamics_metrics,
        "part3_counterfactual_virtual_doe": counterfactual_metrics,
        "part4_intent_to_action_conformal_and_safety_shield": planner_metrics,
    }

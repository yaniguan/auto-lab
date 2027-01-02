"""Observable-only likelihood recovery solver (v5) supporting v1 and v2 observables.

Reads only the public input of a recovery item (protocol, deck, trace, targets,
operator_note, and optional v2_observables). Never reads hidden, gold, targets,
or any stored reference.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from labpt.showcase import physchem
from labpt.showcase.labware import (
    delivered_volume_ul,
    get_labware,
    get_pipette,
    liquid_height_mm,
    parse_well_ref,
)
from labpt.showcase.skill2_recovery import teacher as T
from labpt.showcase.skill2_recovery.faults import (
    ALARM_FAULTS,
    GRAV_DENSITY_MG_PER_UL,
    READ_DEPENDENT_FAULTS,
    compatible,
    gold_where,
    run_protocol,
)
from labpt.showcase.skill2_recovery.planner import plan_recovery, stock_wells
from labpt.showcase.skill2_recovery.telemetry import (
    ABS_SD,
    GRAV_SD_MG,
    LLD_SD_MM,
    PH_SD,
    PRESSURE_REL_SD,
    SURVEY_SD_MM,
    TEMP_SD_C,
    observe,
)
from labpt.showcase.skill2_recovery.verifier import classify_wells

CONT_KEYS: dict[str, str] = {
    "partial_clog": "clog_factor",
    "pipette_cal_offset": "factor",
    "mislabeled_stock": "true_factor",
    "temp_drift": "offset_c",
    "edge_evaporation": "k_evap",
    "air_aspiration": "liquid_frac",
    "underfilled_source": "vol_ul",
}

CONT_BOUNDS: dict[str, tuple[float, float]] = {
    "partial_clog": (0.35, 0.995),
    "pipette_cal_offset": (0.75, 1.25),
    "mislabeled_stock": (0.50, 1.70),
    "temp_drift": (-10.0, 10.0),
    "edge_evaporation": (0.01, 2000.0),
    "air_aspiration": (0.02, 0.99),
}

FAULT_PENALTY = 7.0  # Gaussian nats per fault (~3.74 sigma)
MAX_FAULTS = 3


def public_recovery_item(item: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        k: item[k]
        for k in ("id", "skill", "split", "seed")
        if k in item
    }
    out["input"] = item["input"]
    return out


def _infer_task_family(well_targets: Mapping[str, Any]) -> str:
    """Infer recovery protocol family strictly from public well_targets read specs."""
    for spec in well_targets.values():
        read = spec.get("read") if isinstance(spec, Mapping) else None
        if isinstance(read, Mapping) and read.get("kind") == "ph":
            return "buffer"
    return "standard_curve"


def _note_mode(note: str) -> str:
    low = (note or "").lower()
    if "low aspiration" in low:
        return "low_aspiration"
    if "tip missing" in low or "missing tip" in low:
        return "tip_missing"
    if "qc flagged" in low:
        return "qc"
    return "unknown"


def _sim_blank_losses_mg(
    k_evap: float,
    setpoint_c: float,
    trace_steps: Sequence[Mapping[str, Any]],
    blank: Mapping[str, Any],
) -> tuple[float, float]:
    if k_evap <= 0.0:
        return 0.0, 0.0
    n_wells = int(blank["n_wells"])
    area = float(blank["well_area_mm2"])
    init_vol = float(blank["init_vol_ul"])
    pre_hold_s = float(blank["pre_hold_s"])
    vol_rem = init_vol
    pre_ul = min(
        vol_rem,
        physchem.antoine_evaporation_ul(area, setpoint_c, pre_hold_s, 1.0, k_evap),
    )
    vol_rem -= pre_ul
    run_ul = 0.0
    prev_t = 0.0
    for rec in trace_steps:
        if rec.get("op") == "survey":
            continue
        t_now = float(rec.get("clock_s", prev_t))
        dt = max(0.0, t_now - prev_t)
        prev_t = t_now
        if dt <= 0.0 or vol_rem <= 0.0:
            continue
        temps = rec.get("temp_c")
        t_c = float(temps[0]) if temps else setpoint_c
        loss = min(
            vol_rem,
            physchem.antoine_evaporation_ul(area, t_c, dt, 1.0, k_evap),
        )
        vol_rem -= loss
        run_ul += loss
    scale = n_wells * GRAV_DENSITY_MG_PER_UL
    return pre_ul * scale, run_ul * scale


def _closed_form_underfilled_vol(m: "GaussianModel", src: str) -> float | None:
    """Closed-form estimate of underfilled source volume: dead_vol + sum(dispensed_ul)."""
    slot, _ = parse_well_ref(src)
    spec = get_labware(m.cfg["deck"]["slots"][slot]["labware"])
    # Sum grav_mg / GRAV_DENSITY_MG_PER_UL for dispenses immediately fed by aspirates from src
    total_disp_ul = 0.0
    cur_src: dict[str, str] = {}
    n_asp = 0
    for step in sorted(m.obs):
        o = m.obs[step]
        op = o.get("op")
        if op == "aspirate" and o.get("tip_present"):
            pip = o.get("pipette")
            if pip is not None:
                cur_src[pip] = o.get("src", "")
            if o.get("src") == src:
                n_asp += 1
        elif op == "dispense":
            pip = o.get("pipette")
            if pip is not None and cur_src.get(pip) == src and "grav_mg" in o:
                total_disp_ul += max(0.0, float(o["grav_mg"])) / GRAV_DENSITY_MG_PER_UL
    if n_asp == 0 or total_disp_ul <= 0.0:
        return None
    return float(spec.dead_vol_ul) + total_disp_ul


class GaussianModel:
    def __init__(self, item: Mapping[str, Any], max_sim_calls: int = 200000):
        inp = item["input"]
        d = inp["deck_initial"]
        self.inp = inp
        self.family = _infer_task_family(inp["well_targets"])
        self.note_mode = _note_mode(str(inp.get("operator_note", "")))
        self.cfg = {"deck": d["deck"], "pipettes": d["pipettes"], "tipracks": d["tipracks"]}
        self.protocol = inp["protocol"]["actions"]
        self.f_step = int(inp["failure_step"])
        self.targets = inp["well_targets"]
        self.setpoint = float(inp["temp_setpoint_c"])
        self.obs = {r["step"]: r for r in inp["trace"] if r.get("op") != "survey"}
        self.obs_survey = next(r for r in inp["trace"] if r.get("op") == "survey")
        self.v2 = inp.get("v2_observables")
        self.calls = 0
        self.budget = max_sim_calls
        self.ref_state = self._run(())
        self.ref = self._predict_from(self.ref_state)
        self.cache: dict[str, float] = {}

        # Precompute pipette check nominal masses if v2 is present
        self._v2_pip_nom: dict[str, tuple[float, float, list[float]]] = {}
        if isinstance(self.v2, Mapping) and "pipette_cal_check" in self.v2:
            for mount, chk in self.v2["pipette_cal_check"].items():
                spec = get_pipette(chk["pipette_model"])
                v_nom = delivered_volume_ul(spec, float(chk["vol_requested_ul"]))
                self._v2_pip_nom[mount] = (
                    v_nom * GRAV_DENSITY_MG_PER_UL,
                    float(chk["balance_sd_mg"]),
                    [float(g) for g in chk["grav_mg"]],
                )

    def _run(self, faults: Sequence[Mapping[str, Any]]):
        self.calls += 1
        return run_protocol(self.cfg, self.protocol, faults, max_primitives=self.f_step).state

    def _predict_from(self, state) -> dict[str, Any]:
        tr = observe(state, self.ref_state, self.targets, None)
        return {"records": {r["step"]: r for r in tr if r.get("op") != "survey"}, "survey": tr[-1]}

    def loglik(self, faults: Sequence[Mapping[str, Any]]) -> float:
        key = repr(sorted(repr(sorted(f.items())) for f in faults))
        if key in self.cache:
            return self.cache[key]
        if self.calls >= self.budget:
            return -math.inf
        try:
            state = self._run(faults)
            pred = self._predict_from(state)
        except (ValueError, KeyError):
            self.cache[key] = -math.inf
            return -math.inf

        ll = 0.0
        best_rh_bonus = 0.0

        a_max_fault = None
        mislabel_by_well: dict[str, float] = {}
        cal_by_pip: dict[str, float] = {}
        k_evap = 0.0
        for f in faults:
            ft = f["fault"]
            if ft == "reader_saturation":
                a_max_fault = float(f["a_max"])
            elif ft == "mislabeled_stock":
                slot, well = parse_well_ref(f["well"])
                mislabel_by_well[f"{slot}:{well}"] = float(f["true_factor"])
            elif ft == "pipette_cal_offset":
                cal_by_pip[str(f["pipette"])] = float(f["factor"])
            elif ft == "edge_evaporation":
                k_evap = float(f["k_evap"])

        for step, o in self.obs.items():
            p = pred["records"].get(step)
            if p is None:
                ll -= 200.0
                continue
            if o.get("tip_present") is not None and o.get("tip_present") != p.get("tip_present"):
                ll -= 200.0

            # Pressure + exact latent pressure_spike bonus
            if "pressure_peak_kPa" in o and "pressure_peak_kPa" in p and p["pressure_peak_kPa"] > 0:
                r_pk = o["pressure_peak_kPa"] / p["pressure_peak_kPa"]
                z_pk = (r_pk - 1.0) / PRESSURE_REL_SD
                term_pk = 0.5 * z_pk * z_pk
                ll -= term_pk
                if "pressure_plateau_kPa" in o and "pressure_plateau_kPa" in p and p["pressure_plateau_kPa"] > 0:
                    r_pl = o["pressure_plateau_kPa"] / p["pressure_plateau_kPa"]
                    spike_ratio = r_pk / r_pl if r_pl > 0 else 0.0
                    if 1.20 <= spike_ratio <= 1.65 and z_pk > 3.5:
                        z_pl = (r_pl - 1.0) / (PRESSURE_REL_SD * 1.12)
                        bonus = term_pk - 0.5 * z_pl * z_pl - 3.0
                        if bonus > best_rh_bonus:
                            best_rh_bonus = bonus

            if "lld_height_mm" in o and "lld_height_mm" in p:
                z = (o["lld_height_mm"] - p["lld_height_mm"]) / LLD_SD_MM
                ll -= 0.5 * z * z

            # Gravimetry + exact latent grav_outlier bonus
            if "grav_mg" in o and "grav_mg" in p:
                pg = p["grav_mg"]
                z = (o["grav_mg"] - pg) / GRAV_SD_MG
                term_g = 0.5 * z * z
                ll -= term_g
                if pg > 0.5:
                    ratio = o["grav_mg"] / pg
                    if 0.81 <= ratio <= 0.955 and z < -3.0:
                        bonus = term_g - math.log(0.07 * pg / GRAV_SD_MG + 1.0)
                        if bonus > best_rh_bonus:
                            best_rh_bonus = bonus

            for k, v in o.get("abs_reads", {}).items():
                pv = p.get("abs_reads", {}).get(k, 0.0)
                if a_max_fault is not None and abs(v - a_max_fault) < 1e-6 and abs(pv - a_max_fault) < 1e-6:
                    continue
                sd = ABS_SD[0] + ABS_SD[1] * abs(pv)
                z = (v - pv) / sd
                ll -= 0.5 * z * z

            for k, v in o.get("ph_reads", {}).items():
                pv = p.get("ph_reads", {}).get(k, 7.0)
                z = (v - pv) / PH_SD
                ll -= 0.5 * z * z

            # Temperature + exact latent temp_blip bonus
            if o.get("temp_c") and p.get("temp_c"):
                term_t = 0.0
                d0 = float(o["temp_c"][0]) - float(p["temp_c"][0])
                for ov, pv in zip(o["temp_c"], p["temp_c"]):
                    z = (ov - pv) / TEMP_SD_C
                    term_t += 0.5 * z * z
                ll -= term_t
                if 2.2 <= abs(d0) <= 4.3:
                    bonus = term_t - math.log(3.0 / TEMP_SD_C)
                    if bonus > best_rh_bonus:
                        best_rh_bonus = bonus

        for ref_w, h in self.obs_survey["lld_heights_mm"].items():
            ph = pred["survey"]["lld_heights_mm"][ref_w]
            z = (h - ph) / SURVEY_SD_MM
            ll -= 0.5 * z * z

        ll += best_rh_bonus

        # --- v2 observable likelihood terms (present only on v2 items) ---
        if isinstance(self.v2, Mapping):
            # 1. Per-stock concentration assays
            assays = self.v2.get("stock_assays")
            if assays:
                rel_sd = float(
                    self.v2.get("physical_constants", {})
                    .get("sensor_noise", {})
                    .get("stock_assay_rel_sd", 0.01)
                )
                for ref_w, sp_map in assays.items():
                    f_val = mislabel_by_well.get(ref_w, 1.0)
                    if f_val <= 0.0:
                        self.cache[key] = -math.inf
                        return -math.inf
                    for entry in sp_map.values():
                        c_lab = float(entry["label_mM"])
                        c_obs = float(entry["measured_mM"])
                        if c_lab > 0.0 and c_obs > 0.0:
                            z = math.log(c_obs / (c_lab * f_val)) / rel_sd
                            ll -= 0.5 * z * z

            # 2. Pre-run pipette gravimetric calibration check
            for mount, (nom_mg, b_sd, gravs) in self._v2_pip_nom.items():
                cal = cal_by_pip.get(mount, 1.0)
                pred_g = nom_mg * cal
                for g in gravs:
                    z = (g - pred_g) / b_sd
                    ll -= 0.5 * z * z

            # 3. Evaporation blank (tare-invariant 3-weighing Gaussian)
            blank = self.v2.get("evap_blank")
            if blank:
                b_sd = float(blank["balance_sd_mg"])
                d1_obs = float(blank["mass_pre_mg"]) - float(blank["mass_start_mg"])
                d2_obs = float(blank["mass_start_mg"]) - float(blank["mass_end_mg"])
                d1_pred, d2_pred = _sim_blank_losses_mg(k_evap, self.setpoint, state.trace, blank)
                r1 = d1_obs - d1_pred
                r2 = d2_obs - d2_pred
                ll -= (r1 * r1 + r1 * r2 + r2 * r2) / (3.0 * b_sd * b_sd)

        self.cache[key] = ll
        return ll


def _is_structurally_valid(m: GaussianModel, hyp: Sequence[Mapping[str, Any]]) -> bool:
    if not hyp:
        return False
    types = [h["fault"] for h in hyp]
    if not compatible(types, m.family):
        return False
    s = set(types)
    mode = m.note_mode
    if mode == "low_aspiration":
        if not (s & {"air_aspiration", "underfilled_source"}):
            return False
        if s & READ_DEPENDENT_FAULTS:
            return False
    elif mode == "tip_missing":
        if "tiprack_misreg" not in s:
            return False
        if s & READ_DEPENDENT_FAULTS:
            return False
    elif mode == "qc":
        if s & ALARM_FAULTS:
            return False
    return True


def _is_partial_valid(m: GaussianModel, hyp: Sequence[Mapping[str, Any]]) -> bool:
    """Check whether hyp can be a subset of a structurally valid hypothesis."""
    if not hyp:
        return True
    types = [h["fault"] for h in hyp]
    if not compatible(types, m.family):
        return False
    s = set(types)
    mode = m.note_mode
    if mode in ("low_aspiration", "tip_missing"):
        if s & READ_DEPENDENT_FAULTS:
            return False
        if mode == "low_aspiration" and "tiprack_misreg" in s:
            return False
        if mode == "tip_missing" and (s & {"air_aspiration", "underfilled_source"}):
            return False
    elif mode == "qc":
        if s & ALARM_FAULTS:
            return False
    return True


def propose_candidates(m: GaussianModel) -> list[dict[str, Any]]:
    obs, ref = m.obs, m.ref["records"]
    deck = m.cfg["deck"]
    cands: list[dict[str, Any]] = []

    def p_ratio(step: int) -> float | None:
        o, p = obs.get(step, {}), ref.get(step, {})
        if "pressure_peak_kPa" in o and "pressure_peak_kPa" in p and p["pressure_peak_kPa"] > 0:
            r_pk = o["pressure_peak_kPa"] / p["pressure_peak_kPa"]
            if "pressure_plateau_kPa" in o and "pressure_plateau_kPa" in p and p["pressure_plateau_kPa"] > 0:
                r_pl = o["pressure_plateau_kPa"] / p["pressure_plateau_kPa"]
                if r_pl > 0 and 1.20 <= r_pk / r_pl <= 1.65:
                    return r_pl
            return r_pk
        return None

    # 1. Partial clog: best change-point per mount
    best_clog_by_mount: dict[str, tuple[float, dict[str, Any]]] = {}
    for mount, steps in T._segments(obs):
        rs = [(s, p_ratio(s)) for s in steps if obs[s].get("tip_present")]
        rs = [(s, r) for s, r in rs if r is not None]
        if not rs:
            continue
        for i in range(len(rs)):
            suffix = [r for _, r in rs[i:] if r > 0.85]
            if not suffix:
                continue
            med_r = statistics.median(suffix)
            if med_r > 1.025:
                gain = sum(
                    (math.log(r) ** 2 - (math.log(r) - math.log(med_r)) ** 2)
                    for r in suffix
                ) / (PRESSURE_REL_SD ** 2)
                cand = {
                    "fault": "partial_clog",
                    "pipette": mount,
                    "clog_factor": min(0.995, 1.0 / med_r),
                    "onset_step": rs[i][0],
                }
                if mount not in best_clog_by_mount or gain > best_clog_by_mount[mount][0]:
                    best_clog_by_mount[mount] = (gain, cand)
    for mount, (gain, cand) in best_clog_by_mount.items():
        if gain > 3.0:
            cands.append(cand)

    # 2. Pipette calibration offset: ALWAYS propose every mount with clog-independent seed
    for mount in sorted(m.cfg["pipettes"]):
        if mount in m._v2_pip_nom:
            nom_mg, _, gravs = m._v2_pip_nom[mount]
            f0 = max(0.76, min(1.24, statistics.mean(gravs) / nom_mg))
        else:
            # Clog-independent seed: grav_ratio * pressure_ratio cancels clog_factor
            prod_gs = []
            raw_gs = []
            last_pr_by_mount: dict[str, float] = {}
            for step in sorted(obs):
                o = obs[step]
                if o.get("op") == "aspirate" and o.get("pipette") == mount:
                    pr = p_ratio(step)
                    if pr is not None and 0.70 <= pr <= 2.5:
                        last_pr_by_mount[mount] = pr
                elif o.get("op") == "dispense" and o.get("pipette") == mount and "grav_mg" in o and "grav_mg" in ref.get(step, {}):
                    p_g = ref[step]["grav_mg"]
                    if p_g > 0.5:
                        gr = o["grav_mg"] / p_g
                        if 0.65 <= gr <= 1.35:
                            raw_gs.append(gr)
                            if mount in last_pr_by_mount:
                                prod_gs.append(gr * last_pr_by_mount[mount])
            src_gs = prod_gs if prod_gs else raw_gs
            f0 = max(0.80, min(1.20, statistics.median(src_gs))) if src_gs else 1.0
        cands.append({"fault": "pipette_cal_offset", "pipette": mount, "factor": f0})

    # 3. Underfilled source & Air aspiration
    seen_src: dict[str, list[int]] = {}
    last_asp_src: str | None = None
    for step in sorted(obs):
        o = obs[step]
        if o.get("op") == "aspirate" and o.get("tip_present"):
            seen_src.setdefault(o["src"], []).append(step)
            last_asp_src = o["src"]

    if m.note_mode != "qc":
        for src, steps in sorted(seen_src.items()):
            slot, _ = parse_well_ref(src)
            spec = get_labware(deck["slots"][slot]["labware"])
            first = steps[0]
            gap = ref[first]["lld_height_mm"] - obs[first]["lld_height_mm"]
            cf_v = _closed_form_underfilled_vol(m, src)
            if gap > 0.10 or (m.note_mode == "low_aspiration" and src == last_asp_src):
                if cf_v is not None:
                    est_v = cf_v
                else:
                    diffs_mm = [ref[s]["lld_height_mm"] - obs[s]["lld_height_mm"] for s in steps]
                    med_gap = statistics.median(diffs_mm)
                    est_v = max(1.0, (ref[first]["lld_height_mm"] - med_gap) * spec.well_area_mm2)
                cands.append({"fault": "underfilled_source", "well": src, "vol_ul": est_v})

            air_steps = [s for s in steps if (p_ratio(s) or 1.0) < 0.85]
            if air_steps or (m.note_mode == "low_aspiration" and src == last_asp_src):
                if air_steps:
                    s0 = air_steps[0]
                    idx = steps.index(s0)
                    z_hi = obs[steps[idx - 1]]["lld_height_mm"] if idx > 0 else obs[s0]["lld_height_mm"] + 0.5
                    z_mm = 0.5 * (obs[s0]["lld_height_mm"] + z_hi)
                    frac = max(0.05, min(0.95, statistics.median(p_ratio(s) or 0.5 for s in air_steps)))
                else:
                    z_mm = obs[steps[-1]]["lld_height_mm"] + 0.25
                    frac = 0.5
                cands.append({"fault": "air_aspiration", "well": src, "z_mm": z_mm, "liquid_frac": frac})

    # 4. Tiprack misregistration
    if m.note_mode != "qc":
        bad = [obs[s]["position"] for s in sorted(obs) if obs[s].get("op") == "pick_up_tip" and not obs[s].get("tip_present") and obs[s].get("position")]
        if bad:
            slot, pos = parse_well_ref(bad[0])
            row, col = ord(pos[0]) - 65, int(pos[1:])
            positions = [f"{slot}:{chr(65 + r)}{col}" for r in range(row, 8)]
            cands.append({"fault": "tiprack_misreg", "rack": slot, "positions": positions})

    # 5. Temp drift (skip single-step isolated blips via neighbor agreement)
    devs = []
    for step in sorted(obs):
        o, p = obs[step], ref.get(step, {})
        if o.get("temp_c") and p.get("temp_c"):
            devs.append((step, o["temp_c"][0] - p["temp_c"][0]))
    for i, (step, d) in enumerate(devs):
        if abs(d) > 0.35 and i + 1 < len(devs) and abs(devs[i + 1][1]) > 0.35 and (d * devs[i + 1][1] > 0):
            offset = statistics.median(x for _, x in devs[i:])
            cands.append({"fault": "temp_drift", "offset_c": offset, "onset_step": step})
            break

    # 6. Reader saturation & Mislabeled stock (skip if alarm note forbids read-dependent faults)
    if m.note_mode not in ("low_aspiration", "tip_missing"):
        reads_o: dict[str, float] = {}
        reads_p: dict[str, float] = {}
        phs: list[float] = []
        for step, o in obs.items():
            for k, v in o.get("abs_reads", {}).items():
                reads_o[k] = v
                reads_p[k] = ref.get(step, {}).get("abs_reads", {}).get(k, 0.0)
            for k, v in o.get("ph_reads", {}).items():
                phs.append(v - ref.get(step, {}).get("ph_reads", {}).get(k, v))
        clipped: list[str] = []
        if reads_o and m.family == "standard_curve":
            top = max(reads_o.values())
            clipped = [k for k, v in reads_o.items() if abs(v - top) < 1e-9 and reads_p[k] > top + 0.015]
            if clipped:
                cands.append({"fault": "reader_saturation", "a_max": top})

        stocks = stock_wells(deck)
        added_ms_wells: set[str] = set()
        # On v2: propose any stock well whose independent assay deviates > 3.5%
        if isinstance(m.v2, Mapping) and m.v2.get("stock_assays"):
            for ref_w, sp_map in sorted(m.v2["stock_assays"].items()):
                ratios_v2 = [
                    float(e["measured_mM"]) / float(e["label_mM"])
                    for e in sp_map.values()
                    if float(e["label_mM"]) > 0 and float(e["measured_mM"]) > 0
                ]
                if ratios_v2:
                    med_v2 = statistics.median(ratios_v2)
                    if abs(math.log(med_v2)) > 0.035:
                        cands.append({"fault": "mislabeled_stock", "well": ref_w, "true_factor": max(0.55, min(1.65, med_v2))})
                        added_ms_wells.add(ref_w)

        ratios = [reads_o[k] / reads_p[k] for k in reads_o if k not in clipped and reads_p[k] > 0.05]
        species = [s for t in m.targets.values() for s in t.get("species", {})]
        if ratios and abs(statistics.median(ratios) - 1.0) > 0.015:
            dye = next((s for s in species if s in physchem.DYE_PARAMS), None)
            if dye in stocks and stocks[dye] not in added_ms_wells:
                cands.append({"fault": "mislabeled_stock", "well": stocks[dye], "true_factor": max(0.55, min(1.65, statistics.median(ratios)))})
                added_ms_wells.add(stocks[dye])
        if phs and abs(statistics.median(phs)) > 0.015:
            dph = statistics.median(phs)
            for s, sign in (("acid", -1.0), ("base", 1.0)):
                name = next((bp[s] for bp in physchem.BUFFER_PARAMS.values() if bp[s] in species), None)
                if name in stocks and stocks[name] not in added_ms_wells:
                    f0 = max(0.55, min(1.65, 10.0 ** (sign * dph)))
                    cands.append({"fault": "mislabeled_stock", "well": stocks[name], "true_factor": f0})
                    added_ms_wells.add(stocks[name])

    # 7. Edge evaporation: propose whenever edge wells exist
    plate = parse_well_ref(next(iter(m.targets)))[0]
    spec = get_labware(deck["slots"][plate]["labware"])
    edge = []
    for ref_w in m.targets:
        _, name = parse_well_ref(ref_w)
        row, col = ord(name[0]) - 65, int(name[1:])
        if row in (0, spec.rows - 1) or col in (1, spec.cols):
            edge.append(ref_w)
    if edge:
        k0 = 50.0
        if isinstance(m.v2, Mapping) and m.v2.get("evap_blank"):
            blank = m.v2["evap_blank"]
            tot_obs = float(blank["mass_pre_mg"]) - float(blank["mass_end_mg"])
            u_pre, u_run = _sim_blank_losses_mg(1.0, m.setpoint, m.ref_state.trace, blank)
            u_tot = u_pre + u_run
            if u_tot > 1e-9 and tot_obs > 0.3:
                k0 = max(1.0, min(1900.0, tot_obs / u_tot))
        else:
            survey_o = m.obs_survey["lld_heights_mm"]
            survey_p = m.ref["survey"]["lld_heights_mm"]
            unit = {"fault": "edge_evaporation", "plate": plate, "wells": sorted(edge), "k_evap": 1.0}
            st = m._run([unit])
            pred_unit = [survey_p[w] - liquid_height_mm(spec, st.well(w).vol_ul) for w in edge if survey_p[w] > 0]
            obs_loss = [survey_p[w] - survey_o[w] for w in edge if survey_p[w] > 0]
            ks = [o / p for o, p in zip(obs_loss, pred_unit) if p > 1e-6 and o > 0]
            if ks:
                k0 = max(1.0, min(1900.0, statistics.median(ks)))
        cands.append({"fault": "edge_evaporation", "plate": plate, "wells": sorted(edge), "k_evap": k0})

    return cands


def _safe_neg(val: float) -> float:
    return -val if math.isfinite(val) else 1e12


def _uf_estimate(m: GaussianModel, others: Sequence[Mapping[str, Any]], f: Mapping[str, Any], fast: bool = False):
    src = f["well"]
    c = float(f["vol_ul"])
    cf = _closed_form_underfilled_vol(m, src)

    def fn(v: float) -> float:
        return m.loglik([*others, dict(f, vol_ul=float(v))])

    if fast:
        pts = [c]
        if cf is not None:
            pts.append(cf)
        grid = np.unique(np.concatenate([
            np.linspace(max(1.0, p - 40.0), p + 40.0, 21) for p in pts
        ]))
    else:
        pts = [c]
        if cf is not None:
            pts.append(cf)
        lo = max(1.0, min(pts) * 0.6 - 50.0)
        hi = max(pts) * 1.4 + 50.0
        coarse = np.linspace(lo, hi, 81)
        fine = np.concatenate([np.arange(max(1.0, p - 15.0), p + 15.0, 0.5) for p in pts])
        grid = np.unique(np.concatenate([coarse, fine]))

    lls = np.array([fn(v) for v in grid])
    peaks = [
        i for i in range(len(grid))
        if (i == 0 or lls[i] >= lls[i - 1]) and (i == len(grid) - 1 or lls[i] >= lls[i + 1])
    ]
    peaks = sorted(peaks, key=lambda i: -lls[i])[:4]
    best = (float(lls[int(np.argmax(lls))]), float(grid[int(np.argmax(lls))]))
    for i in peaks:
        lo_b = float(grid[max(0, i - 1)])
        hi_b = float(grid[min(len(grid) - 1, i + 1)])
        if hi_b <= lo_b:
            continue
        r = minimize_scalar(lambda v: _safe_neg(fn(v)), bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-3})
        val = fn(float(r.x))
        if val > best[0]:
            best = (val, float(r.x))
    return best


def _refine_evap_given_others(m: GaussianModel, others: Sequence[Mapping[str, Any]], f: Mapping[str, Any]):
    def fn(v: float) -> float:
        return m.loglik([*others, dict(f, k_evap=float(v))])

    c = float(f["k_evap"])
    if isinstance(m.v2, Mapping) and m.v2.get("evap_blank"):
        # High-SNR blank pins k_evap tightly around c
        grid = np.unique(np.concatenate([
            np.geomspace(0.05, 1900.0, 17),
            np.linspace(max(0.05, c * 0.85), min(1999.0, c * 1.15), 11),
        ]))
    else:
        grid = np.geomspace(0.05, 1900.0, 29)
        if 0.05 <= c <= 1900.0:
            grid = np.unique(np.concatenate([grid, [c]]))
    lls = [fn(v) for v in grid]
    i = int(np.argmax(lls))
    lo = float(grid[max(0, i - 1)])
    hi = float(grid[min(len(grid) - 1, i + 1)])
    if hi <= lo:
        return (float(lls[i]), float(grid[i]))
    r = minimize_scalar(lambda v: _safe_neg(fn(v)), bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
    val = fn(float(r.x))
    if val >= lls[i]:
        return (val, float(r.x))
    return (float(lls[i]), float(grid[i]))


def _refine_cont(m: GaussianModel, others: Sequence[Mapping[str, Any]], f: Mapping[str, Any], fast: bool = False):
    ft = f["fault"]
    if ft == "edge_evaporation":
        return _refine_evap_given_others(m, others, f)
    if ft == "underfilled_source":
        return _uf_estimate(m, others, f, fast=fast)
    k = CONT_KEYS.get(ft)
    if k is None:
        return None
    c = float(f[k])

    def fn(v: float) -> float:
        return m.loglik([*others, dict(f, **{k: float(v)})])

    if ft == "pipette_cal_offset":
        grid = np.unique(np.concatenate([np.linspace(0.76, 1.24, 17), np.linspace(max(0.75, c - 0.05), min(1.25, c + 0.05), 9)]))
    elif ft == "partial_clog":
        grid = np.unique(np.concatenate([np.linspace(0.45, 0.99, 15), np.linspace(max(0.35, c - 0.08), min(0.995, c + 0.08), 9)]))
    elif ft == "mislabeled_stock":
        grid = np.unique(np.concatenate([np.linspace(0.55, 1.65, 17), c * np.linspace(0.9, 1.1, 9)]))
    elif ft == "temp_drift":
        grid = np.linspace(c - 1.5, c + 1.5, 13)
    elif ft == "air_aspiration":
        grid = np.linspace(0.05, 0.95, 15)
    else:
        return None

    lls = [fn(v) for v in grid]
    i = int(np.argmax(lls))
    lo = float(grid[max(0, i - 1)])
    hi = float(grid[min(len(grid) - 1, i + 1)])
    if hi <= lo:
        return (float(lls[i]), float(grid[i]))
    r = minimize_scalar(lambda v: _safe_neg(fn(v)), bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    val = fn(float(r.x))
    if val >= lls[i]:
        return (val, float(r.x))
    return (float(lls[i]), float(grid[i]))


def _refine_discrete(m: GaussianModel, others: Sequence[Mapping[str, Any]], f: Mapping[str, Any], full_search: bool = False):
    ft = f["fault"]
    best_ll = m.loglik([*others, f])
    best_f = dict(f)

    if ft == "air_aspiration":
        src = f["well"]
        st_o = m._run(others)
        pred_o = m._predict_from(st_o)["records"]
        steps = [s for s in sorted(m.obs) if m.obs[s].get("op") == "aspirate" and m.obs[s].get("tip_present") and m.obs[s].get("src") == src]
        hs_p = [pred_o[s]["lld_height_mm"] for s in steps if s in pred_o]
        hs_o = [m.obs[s]["lld_height_mm"] for s in steps if m.obs[s].get("lld_height_mm") is not None]
        cand_zs: list[float] = []
        for hs in (hs_p, hs_o):
            if hs:
                cand_zs.extend([hs[0] + 0.25] + [w * hs[i] + (1.0 - w) * hs[i - 1] for i in range(1, len(hs)) for w in (0.25, 0.5, 0.75)] + [hs[-1] - 0.1])
        if cand_zs:
            for z in cand_zs:
                f_try = dict(f, z_mm=float(z))
                ll = m.loglik([*others, f_try])
                if ll > best_ll + 1e-6:
                    best_ll = ll
                    best_f = f_try
        return best_ll, best_f

    if ft == "partial_clog":
        mount = f["pipette"]
        cur_onset = int(f["onset_step"])
        segs = [steps for mnt, steps in T._segments(m.obs) if mnt == mount and steps]
        if full_search:
            cand_steps = [s for steps in segs for s in steps]
        else:
            cand_steps = []
            for steps in segs:
                if cur_onset in steps:
                    cand_steps = steps
                    break
            if not cand_steps and segs:
                cand_steps = [s for steps in segs for s in steps]
        others_cf = []
        for g in others:
            if g["fault"] == "underfilled_source":
                cf = _closed_form_underfilled_vol(m, g["well"])
                others_cf.append(dict(g, vol_ul=cf) if cf is not None else g)
            else:
                others_cf.append(g)
        has_uf = any(g["fault"] == "underfilled_source" for g in others)
        for s in cand_steps:
            if s == cur_onset:
                continue
            f_try = dict(f, onset_step=int(s))
            ll = m.loglik([*others, f_try])
            if has_uf:
                ll_cf = m.loglik([*others_cf, f_try])
                if ll_cf > ll:
                    ll = ll_cf
            if ll > best_ll + 1e-6:
                best_ll = ll
                best_f = f_try
        return best_ll, best_f

    if ft == "temp_drift":
        cur_onset = int(f["onset_step"])
        t_steps = [s for s in sorted(m.obs) if m.obs[s].get("temp_c")]
        if cur_onset in t_steps:
            idx = t_steps.index(cur_onset)
            for s in t_steps[max(0, idx - 3): min(len(t_steps), idx + 4)]:
                if s == cur_onset:
                    continue
                f_try = dict(f, onset_step=int(s))
                ll = m.loglik([*others, f_try])
                if ll > best_ll + 1e-6:
                    best_ll = ll
                    best_f = f_try
        return best_ll, best_f

    return best_ll, best_f


def _bounds_for(f: Mapping[str, Any]) -> tuple[float, float] | None:
    ft = f["fault"]
    if ft in CONT_BOUNDS:
        return CONT_BOUNDS[ft]
    if ft == "underfilled_source":
        v = float(f["vol_ul"])
        return (max(1.0, v - 500.0), v + 500.0)
    return None


def _refine_hyp(
    m: GaussianModel,
    hyp: list[dict[str, Any]],
    joint_nm: bool = True,
    passes: int = 2,
    fast: bool = False,
) -> tuple[float, list[dict[str, Any]]]:
    hyp = [dict(h) for h in hyp]
    # Anchor underfilled_source to closed form if it improves likelihood
    for j, h in enumerate(hyp):
        if h["fault"] == "underfilled_source":
            cf = _closed_form_underfilled_vol(m, h["well"])
            if cf is not None:
                trial = [dict(g) for g in hyp]
                trial[j]["vol_ul"] = cf
                if m.loglik(trial) > m.loglik(hyp) + 1e-6:
                    hyp = trial
    # Decouple partial_clog + pipette_cal_offset on same mount if clog absorbed cal
    for j, h in enumerate(hyp):
        if h["fault"] == "partial_clog":
            for q, g in enumerate(hyp):
                if g["fault"] == "pipette_cal_offset" and g["pipette"] == h["pipette"]:
                    cal_v = float(g["factor"])
                    if cal_v > 0.5:
                        trial = [dict(x) for x in hyp]
                        trial[j]["clog_factor"] = min(0.995, max(0.35, float(h["clog_factor"]) / cal_v))
                        if m.loglik(trial) > m.loglik(hyp) + 1e-6:
                            hyp = trial
    # Joint discrete search when both partial_clog and air_aspiration are present
    clog_idx = next((j for j, h in enumerate(hyp) if h["fault"] == "partial_clog"), None)
    air_idx = next((j for j, h in enumerate(hyp) if h["fault"] == "air_aspiration"), None)
    if clog_idx is not None and air_idx is not None and not fast:
        mount = hyp[clog_idx]["pipette"]
        src = hyp[air_idx]["well"]
        segs = [steps for mnt, steps in T._segments(m.obs) if mnt == mount and steps]
        onset_cands = [s for steps in segs for s in steps]
        others_no_air = [g for q, g in enumerate(hyp) if q != air_idx]
        st_o = m._run(others_no_air)
        pred_o = m._predict_from(st_o)["records"]
        a_steps = [s for s in sorted(m.obs) if m.obs[s].get("op") == "aspirate" and m.obs[s].get("tip_present") and m.obs[s].get("src") == src]
        hs = [pred_o[s]["lld_height_mm"] for s in a_steps if s in pred_o]
        z_cands = ([hs[0] + 0.25] + [0.5 * (hs[i] + hs[i - 1]) for i in range(1, len(hs))] + [hs[-1] - 0.1]) if hs else [hyp[air_idx]["z_mm"]]
        best_ll = m.loglik(hyp)
        best_pair = (hyp[clog_idx]["onset_step"], hyp[air_idx]["z_mm"])
        for ons in onset_cands:
            for zv in z_cands:
                trial = [dict(g) for g in hyp]
                trial[clog_idx]["onset_step"] = int(ons)
                trial[air_idx]["z_mm"] = float(zv)
                ll_t = m.loglik(trial)
                if ll_t > best_ll + 1e-6:
                    best_ll = ll_t
                    best_pair = (int(ons), float(zv))
        hyp[clog_idx]["onset_step"], hyp[air_idx]["z_mm"] = best_pair
    for _ in range(passes):
        changed = False
        for j, h in enumerate(hyp):
            others = [g for q, g in enumerate(hyp) if q != j]
            cur_ll = m.loglik(hyp)
            if h["fault"] in ("air_aspiration", "partial_clog", "temp_drift"):
                dll, df = _refine_discrete(m, others, h, full_search=(not fast))
                if dll > cur_ll + 1e-6:
                    hyp[j] = df
                    h = df
                    cur_ll = dll
                    changed = True
            if h["fault"] in CONT_KEYS:
                r = _refine_cont(m, others, h, fast=fast)
                if r is not None and r[0] > cur_ll + 1e-6:
                    hyp[j] = dict(h, **{CONT_KEYS[h["fault"]]: r[1]})
                    changed = True
        if not changed:
            break

    # Joint Nelder-Mead over ALL continuous faults INCLUDING underfilled_source
    cont_idxs = [j for j, h in enumerate(hyp) if _bounds_for(h) is not None]
    if joint_nm and len(cont_idxs) >= 2:
        x0 = np.array([float(hyp[j][CONT_KEYS[hyp[j]["fault"]]]) for j in cont_idxs], dtype=float)
        bounds = [_bounds_for(hyp[j]) for j in cont_idxs]
        base_ll = m.loglik(hyp)

        def obj(vec: np.ndarray) -> float:
            trial = [dict(h) for h in hyp]
            for val, j, bnd in zip(vec, cont_idxs, bounds):
                lo, hi = bnd
                if val < lo or val > hi:
                    return 1e12
                trial[j][CONT_KEYS[trial[j]["fault"]]] = float(val)
            return _safe_neg(m.loglik(trial))

        steps = []
        for v, j in zip(x0, cont_idxs):
            ft = hyp[j]["fault"]
            if ft == "edge_evaporation":
                steps.append(max(abs(v) * 0.05, 2.0))
            elif ft == "underfilled_source":
                steps.append(max(abs(v) * 0.02, 5.0))
            else:
                steps.append(max(abs(v) * 0.04, 0.015))
        simplex = np.tile(x0, (len(x0) + 1, 1))
        for k_i in range(len(x0)):
            lo, hi = bounds[k_i]
            simplex[k_i + 1, k_i] = np.clip(x0[k_i] + steps[k_i], lo, hi)
        res = minimize(
            obj,
            x0,
            method="Nelder-Mead",
            options={"initial_simplex": simplex, "maxiter": 80, "xatol": 1e-4, "fatol": 1e-3},
        )
        if -res.fun > base_ll + 1e-5:
            for val, j in zip(res.x, cont_idxs):
                hyp[j][CONT_KEYS[hyp[j]["fault"]]] = float(val)
            # Re-check discrete parameters once after joint continuous move
            for j, h in enumerate(hyp):
                if h["fault"] in ("air_aspiration", "partial_clog", "temp_drift"):
                    others = [g for q, g in enumerate(hyp) if q != j]
                    cur_ll = m.loglik(hyp)
                    dll, df = _refine_discrete(m, others, h, full_search=True)
                    if dll > cur_ll + 1e-6:
                        hyp[j] = df
    return m.loglik(hyp), hyp


def _key(f: Mapping[str, Any]) -> tuple[Any, ...]:
    ft = f["fault"]
    return (ft, f.get("pipette"), f.get("well"), f.get("rack"), f.get("plate"))


def _is_slack(f: Mapping[str, Any]) -> bool:
    ft = f["fault"]
    if ft == "pipette_cal_offset" and abs(float(f["factor"]) - 1.0) < 0.015:
        return True
    if ft == "mislabeled_stock" and abs(float(f["true_factor"]) - 1.0) < 0.02:
        return True
    if ft == "partial_clog" and float(f["clog_factor"]) > 0.99:
        return True
    return False


def _backward_prune(m: GaussianModel, hyp: list[dict[str, Any]], score: float) -> tuple[float, list[dict[str, Any]]]:
    """Prune any fault whose removal improves (or barely hurts) penalized log-likelihood."""
    best_sc, best_h = score, hyp
    while len(best_h) > 1:
        improved = False
        for j in range(len(best_h)):
            sub = [dict(g) for q, g in enumerate(best_h) if q != j]
            if not _is_structurally_valid(m, sub):
                continue
            ll_sub, sub_ref = _refine_hyp(m, sub, joint_nm=True, passes=2, fast=False)
            sc_sub = ll_sub - len(sub_ref) * FAULT_PENALTY
            if sc_sub >= best_sc - (12.0 if _is_slack(best_h[j]) else 0.0):
                best_sc, best_h = sc_sub, sub_ref
                improved = True
                break
        if not improved:
            break
    return best_sc, best_h


def search_recovery_v5(
    item: Mapping[str, Any],
    max_faults: int = MAX_FAULTS,
    max_sim_calls: int = 200000,
) -> tuple[list[dict[str, Any]], GaussianModel]:
    m = GaussianModel(public_recovery_item(item), max_sim_calls=max_sim_calls)
    max_faults = max(0, int(max_faults))
    if max_faults == 0:
        return [], m
    cands = propose_candidates(m)
    if not cands:
        return [], m

    # Level 1: refine each single candidate
    l1_results: list[tuple[float, dict[str, Any]]] = []
    for c in cands:
        if not _is_partial_valid(m, [c]):
            continue
        ll, ref_h = _refine_hyp(m, [c], joint_nm=False, passes=1, fast=True)
        l1_results.append((ll, ref_h[0]))
    l1_results.sort(key=lambda t: -t[0])

    all_hyps: list[tuple[float, list[dict[str, Any]]]] = []
    for ll, h in l1_results:
        if _is_structurally_valid(m, [h]):
            all_hyps.append((ll - FAULT_PENALTY, [h]))

    # Level 2: pairs among top 8 + all distinct fault types
    p2 = list(l1_results[:8])
    seen_k = {_key(h) for _, h in p2}
    for ll, h in l1_results[8:]:
        if _key(h) not in seen_k:
            p2.append((ll, h))
            seen_k.add(_key(h))

    cand_by_key = {_key(c): c for c in cands}
    def _best_seed(hyp_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        fresh = [dict(cand_by_key[_key(x)]) if _key(x) in cand_by_key else dict(x) for x in hyp_list]
        return fresh if m.loglik(fresh) > m.loglik(hyp_list) + 1e-6 else [dict(x) for x in hyp_list]

    l2_results: list[tuple[float, list[dict[str, Any]]]] = []
    if max_faults >= 2:
        for i in range(len(p2)):
            for j in range(i + 1, len(p2)):
                h1, h2 = p2[i][1], p2[j][1]
                if _key(h1) == _key(h2):
                    continue
                if not _is_partial_valid(m, [h1, h2]):
                    continue
                ll, hyp_ref = _refine_hyp(m, _best_seed([h1, h2]), joint_nm=False, passes=1, fast=True)
                sc = ll - 2 * FAULT_PENALTY
                l2_results.append((sc, hyp_ref))
                if _is_structurally_valid(m, hyp_ref):
                    all_hyps.append((sc, hyp_ref))
        l2_results.sort(key=lambda t: -t[0])

    # Level 3: extend top 8 pairs with candidates from p2
    if max_faults >= 3:
        seen_triples: set[tuple] = set()
        for _, pair in l2_results[:8]:
            pair_keys = {_key(h) for h in pair}
            for _, h3 in p2:
                k3 = _key(h3)
                if k3 in pair_keys:
                    continue
                tkey = tuple(sorted(pair_keys | {k3}))
                if tkey in seen_triples:
                    continue
                if not _is_structurally_valid(m, [pair[0], pair[1], h3]):
                    continue
                seen_triples.add(tkey)
                hyp = _best_seed([pair[0], pair[1], h3])
                ll, hyp_ref = _refine_hyp(m, hyp, joint_nm=False, passes=1, fast=True)
                sc = ll - 3 * FAULT_PENALTY
                all_hyps.append((sc, hyp_ref))

    all_hyps = [(sc, hyp) for sc, hyp in all_hyps if len(hyp) <= max_faults]
    all_hyps.sort(key=lambda t: -t[0])
    seen_final: set[tuple] = set()
    top_to_polish: list[list[dict[str, Any]]] = []
    for _, hyp in all_hyps:
        sig = tuple(sorted(_key(h) for h in hyp))
        if sig not in seen_final:
            seen_final.add(sig)
            top_to_polish.append(hyp)
            if len(top_to_polish) >= 10:
                break

    best_score = -math.inf
    best_hyp = top_to_polish[0] if top_to_polish else []
    for hyp in top_to_polish:
        ll, hyp_ref = _refine_hyp(m, _best_seed(hyp), joint_nm=True, passes=2, fast=False)
        sc = ll - len(hyp_ref) * FAULT_PENALTY
        if sc > best_score + 1e-9:
            best_score, best_hyp = sc, hyp_ref

    if best_hyp:
        best_score, best_hyp = _backward_prune(m, best_hyp, best_score)

    return best_hyp, m


def solve_recovery_v5(item: Mapping[str, Any]) -> dict[str, Any]:
    faults, m = search_recovery_v5(item)
    state = m._run(faults)
    evap = [w for f in faults if f["fault"] == "edge_evaporation" for w in f["wells"]]
    classes = classify_wells(state, m.ref_state, m.targets, m.setpoint, evap)
    diagnosis = [
        {
            "fault": f["fault"],
            "where": gold_where(f),
            "evidence_steps": [int(f["onset_step"])] if "onset_step" in f else [],
        }
        for f in faults
    ]
    return {
        "diagnosis": diagnosis,
        "affected_wells": sorted(classes["affected"]),
        "recovery": plan_recovery(state, m.inp),
    }


# Public tool entrypoints (backward-compatible with v1 and v2 items)
search_recovery = search_recovery_v5
solve_recovery = solve_recovery_v5

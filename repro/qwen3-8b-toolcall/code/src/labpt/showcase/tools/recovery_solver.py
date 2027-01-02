"""Likelihood recovery solver exposed as the tool ``solve_recovery``.

The solver uses only the public input of a recovery item (the protocol, deck,
trace and targets). It never reads ``hidden``, ``gold``, ``targets`` or any
stored reference.

It differs from the previous solver in these ways:

1. Red-herring removal. Each trace carries at most one red-herring transient.
   A pressure spike changes the peak but not the plateau, so the plateau to
   peak ratio identifies it and the clean plateau is scored instead. A
   temperature blip is a single isolated jump. Otherwise the single worst
   gravimetric outlier consistent with a grav outlier is dropped from the
   likelihood (profile over the outlier index).
2. Gaussian likelihood with the known sensor noise sizes, instead of a
   heavy-tailed Student-t likelihood whose per-reading contribution is capped
   and which therefore rejects weak but real faults such as evaporation in a
   single edge well.
3. Candidate faults from residual channels: change-point onsets for partial
   clogs and temperature drift, every pipette mount for calibration offset,
   source-level gaps for underfilled sources, collapsed strokes for air
   aspiration, and an evaporation candidate whenever edge wells exist.
4. Beam search over one, two and three faults. Continuous parameters are
   refined within wide physical bounds, discrete parameters (clog and drift
   onset, air-aspiration immersion height) are searched over their candidate
   values, and the best hypotheses are polished with a joint Nelder-Mead fit
   of all continuous parameters, which separates faults that mask each other
   (for example a clog and a calibration offset on the same mount).
5. At least one fault is always returned, because every item has at least one.

The output has the same schema as before: diagnosis, affected wells, and a
recovery plan from ``planner.plan_recovery`` on the state simulated under the
best hypothesis.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .. import physchem
from ..labware import get_labware, liquid_height_mm, parse_well_ref
from ..skill2_recovery import teacher as T
from ..skill2_recovery.faults import gold_where, run_protocol
from ..skill2_recovery.planner import plan_recovery, stock_wells
from ..skill2_recovery.telemetry import (
    ABS_SD,
    GRAV_SD_MG,
    LLD_SD_MM,
    PH_SD,
    PRESSURE_REL_SD,
    SURVEY_SD_MM,
    TEMP_SD_C,
    observe,
)
from ..skill2_recovery.verifier import classify_wells

MAX_FAULTS = 3
FAULT_PENALTY = 7.0  # Gaussian nats per fault (~3.74 sigma)

CONT_KEYS = {
    "edge_evaporation": "k_evap",
    "pipette_cal_offset": "factor",
    "partial_clog": "clog_factor",
    "temp_drift": "offset_c",
    "mislabeled_stock": "true_factor",
    "air_aspiration": "liquid_frac",
    "underfilled_source": "vol_ul",
}

CONT_BOUNDS = {
    "edge_evaporation": (0.05, 500.0),
    "pipette_cal_offset": (0.75, 1.25),
    "partial_clog": (0.35, 0.995),
    "temp_drift": (-15.0, 15.0),
    "mislabeled_stock": (0.45, 1.80),
    "air_aspiration": (0.01, 0.99),
}


def public_recovery_item(item: Mapping[str, Any]) -> dict[str, Any]:
    return {k: item[k] for k in ("id", "skill", "split", "seed", "index", "input") if k in item}


def _key(f: Mapping[str, Any]) -> tuple:
    return (f["fault"], f.get("pipette"), f.get("well"), f.get("rack"), f.get("plate"))


def detect_red_herring(obs: Mapping[int, Mapping[str, Any]], ref: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    spiked_step = None
    worst_ratio = 1.0
    for step, o in obs.items():
        pk = o.get("pressure_peak_kPa")
        pl = o.get("pressure_plateau_kPa")
        p = ref.get(step, {})
        ppk = p.get("pressure_peak_kPa")
        ppl = p.get("pressure_plateau_kPa")
        if pk and pl and ppk and ppl and pk > 0 and ppk > 0:
            exp_ratio = ppl / ppk
            obs_ratio = pl / pk
            rel = obs_ratio / exp_ratio
            if rel < 0.82 and rel < worst_ratio:
                worst_ratio = rel
                spiked_step = step
    if spiked_step is not None:
        return {"kind": "pressure_spike", "step": spiked_step}

    t_recs = []
    for step in sorted(obs):
        o = obs[step]
        p = ref.get(step, {})
        if o.get("temp_c") and p.get("temp_c"):
            diff = float(np.mean([a - b for a, b in zip(o["temp_c"], p["temp_c"])]))
            t_recs.append((step, diff))
    if len(t_recs) >= 3:
        best_blip = None
        best_jump = 0.0
        for i, (step, d) in enumerate(t_recs):
            nbrs = []
            if i > 0:
                nbrs.append(t_recs[i - 1][1])
            if i + 1 < len(t_recs):
                nbrs.append(t_recs[i + 1][1])
            med_nbr = float(np.median(nbrs))
            jump = abs(d - med_nbr)
            if len(nbrs) == 2 and abs(nbrs[0] - nbrs[1]) > 0.5:
                continue
            if jump > 1.5 and jump > best_jump:
                best_jump = jump
                best_blip = step
        if best_blip is not None:
            return {"kind": "temp_blip", "step": best_blip}

    return {"kind": "maybe_grav", "step": None}


class GaussianModel:
    def __init__(self, item: Mapping[str, Any], max_sim_calls: int = 200000):
        inp = item["input"]
        d = inp["deck_initial"]
        self.inp = inp
        self.cfg = {"deck": d["deck"], "pipettes": d["pipettes"], "tipracks": d["tipracks"]}
        self.protocol = inp["protocol"]["actions"]
        self.f_step = int(inp["failure_step"])
        self.targets = inp["well_targets"]
        self.setpoint = float(inp["temp_setpoint_c"])
        self.obs = {r["step"]: r for r in inp["trace"] if r.get("op") != "survey"}
        self.obs_survey = next(r for r in inp["trace"] if r.get("op") == "survey")
        self.calls = 0
        self.budget = max_sim_calls
        self.ref_state = self._run(())
        self.ref = self._predict_from(self.ref_state)
        self.rh = detect_red_herring(self.obs, self.ref["records"])
        self.cache: dict[str, float] = {}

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
            pred = self._predict_from(self._run(faults))
        except (ValueError, KeyError):
            self.cache[key] = -math.inf
            return -math.inf

        ll = 0.0
        rh_kind = self.rh["kind"]
        rh_step = self.rh["step"]
        grav_penalties: list[float] = []

        a_max_fault = None
        for f in faults:
            if f["fault"] == "reader_saturation":
                a_max_fault = float(f["a_max"])

        for step, o in self.obs.items():
            p = pred["records"].get(step)
            if p is None:
                ll -= 200.0
                continue
            if o.get("tip_present") is not None and o.get("tip_present") != p.get("tip_present"):
                ll -= 200.0

            if "pressure_peak_kPa" in o and "pressure_peak_kPa" in p and p["pressure_peak_kPa"] > 0:
                if rh_kind == "pressure_spike" and step == rh_step:
                    if "pressure_plateau_kPa" in o and "pressure_plateau_kPa" in p and p["pressure_plateau_kPa"] > 0:
                        z = (o["pressure_plateau_kPa"] / p["pressure_plateau_kPa"] - 1.0) / (PRESSURE_REL_SD * 1.12)
                        ll -= 0.5 * z * z
                else:
                    z = (o["pressure_peak_kPa"] / p["pressure_peak_kPa"] - 1.0) / PRESSURE_REL_SD
                    ll -= 0.5 * z * z

            if "lld_height_mm" in o and "lld_height_mm" in p:
                z = (o["lld_height_mm"] - p["lld_height_mm"]) / LLD_SD_MM
                ll -= 0.5 * z * z

            if "grav_mg" in o and "grav_mg" in p:
                z = (o["grav_mg"] - p["grav_mg"]) / GRAV_SD_MG
                term = 0.5 * z * z
                ll -= term
                if rh_kind == "maybe_grav" and p["grav_mg"] > 0.5:
                    ratio = o["grav_mg"] / p["grav_mg"]
                    if 0.80 <= ratio <= 0.955 and z < -3.0:
                        grav_penalties.append(term)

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

            if o.get("temp_c") and p.get("temp_c"):
                if not (rh_kind == "temp_blip" and step == rh_step):
                    for ov, pv in zip(o["temp_c"], p["temp_c"]):
                        z = (ov - pv) / TEMP_SD_C
                        ll -= 0.5 * z * z

        for ref_w, h in self.obs_survey["lld_heights_mm"].items():
            ph = pred["survey"]["lld_heights_mm"][ref_w]
            z = (h - ph) / SURVEY_SD_MM
            ll -= 0.5 * z * z

        if grav_penalties:
            ll += max(grav_penalties)

        self.cache[key] = ll
        return ll


def propose_candidates(m: GaussianModel) -> list[dict[str, Any]]:
    obs, ref = m.obs, m.ref["records"]
    deck = m.cfg["deck"]
    rh = m.rh
    cands: list[dict[str, Any]] = []

    def p_ratio(step: int) -> float | None:
        o, p = obs.get(step, {}), ref.get(step, {})
        if rh["kind"] == "pressure_spike" and step == rh["step"]:
            if "pressure_plateau_kPa" in o and "pressure_plateau_kPa" in p and p["pressure_plateau_kPa"] > 0:
                return o["pressure_plateau_kPa"] / p["pressure_plateau_kPa"]
            return None
        if "pressure_peak_kPa" in o and "pressure_peak_kPa" in p and p["pressure_peak_kPa"] > 0:
            return o["pressure_peak_kPa"] / p["pressure_peak_kPa"]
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
                gain = sum((math.log(r) ** 2 - (math.log(r) - math.log(med_r)) ** 2) for r in suffix) / (PRESSURE_REL_SD ** 2)
                cand = {"fault": "partial_clog", "pipette": mount, "clog_factor": min(0.995, 1.0 / med_r), "onset_step": rs[i][0]}
                if mount not in best_clog_by_mount or gain > best_clog_by_mount[mount][0]:
                    best_clog_by_mount[mount] = (gain, cand)
    for mount, (gain, cand) in best_clog_by_mount.items():
        if gain > 3.0:
            cands.append(cand)

    # 2. Pipette calibration offset: ALWAYS propose every mount
    for mount in sorted(m.cfg["pipettes"]):
        gs = []
        for step, o in obs.items():
            if o.get("op") == "dispense" and o.get("pipette") == mount and "grav_mg" in o and "grav_mg" in ref.get(step, {}):
                p_g = ref[step]["grav_mg"]
                if p_g > 0.5:
                    gs.append(o["grav_mg"] / p_g)
        f0 = max(0.80, min(1.20, statistics.median(gs))) if gs else 1.0
        cands.append({"fault": "pipette_cal_offset", "pipette": mount, "factor": f0})

    # 3. Underfilled source & Air aspiration
    seen_src: dict[str, list[int]] = {}
    for step in sorted(obs):
        o = obs[step]
        if o.get("op") == "aspirate" and o.get("tip_present"):
            seen_src.setdefault(o["src"], []).append(step)

    for src, steps in sorted(seen_src.items()):
        slot, _ = parse_well_ref(src)
        spec = get_labware(deck["slots"][slot]["labware"])
        first = steps[0]
        gap = ref[first]["lld_height_mm"] - obs[first]["lld_height_mm"]
        if gap > 0.12:
            diffs_mm = [ref[s]["lld_height_mm"] - obs[s]["lld_height_mm"] for s in steps]
            med_gap = statistics.median(diffs_mm)
            est_v = max(1.0, (ref[first]["lld_height_mm"] - med_gap) * spec.well_area_mm2)
            cands.append({"fault": "underfilled_source", "well": src, "vol_ul": est_v})

        for idx_s, s in enumerate(steps):
            pr = p_ratio(s)
            grav_r = None
            if s + 1 in obs and obs[s + 1].get("op") == "dispense" and "grav_mg" in obs[s + 1] and "grav_mg" in ref.get(s + 1, {}):
                pg = ref[s + 1]["grav_mg"]
                if pg > 0.5:
                    grav_r = obs[s + 1]["grav_mg"] / pg
            if (pr is not None and pr < 0.90) or (grav_r is not None and grav_r < 0.85):
                h_cur = ref[s]["lld_height_mm"]
                h_prev = ref[steps[idx_s - 1]]["lld_height_mm"] if idx_s > 0 else h_cur + 0.5
                z_mid = 0.5 * (h_cur + h_prev)
                if grav_r is not None and 0.01 < grav_r < 0.98:
                    phi = grav_r
                elif pr is not None:
                    phi = min(0.95, max(0.02, (pr - 0.05) / 0.95))
                else:
                    phi = 0.5
                cands.append({"fault": "air_aspiration", "well": src, "z_mm": z_mid, "liquid_frac": phi})
                break

    # 4. Tiprack misregistration
    for step in sorted(obs):
        o = obs[step]
        if o.get("op") == "pick_up_tip" and o.get("tip_present") is False and o.get("position"):
            slot, pos = parse_well_ref(o["position"])
            row, col = ord(pos[0]) - 65, int(pos[1:])
            positions = [f"{slot}:{chr(65 + r)}{col}" for r in range(row, 8)]
            cands.append({"fault": "tiprack_misreg", "rack": slot, "positions": positions})
            break

    # 5. Temp drift
    devs = []
    for step in sorted(obs):
        if rh["kind"] == "temp_blip" and step == rh["step"]:
            continue
        o, p = obs[step], ref.get(step, {})
        if o.get("temp_c") and p.get("temp_c"):
            devs.append((step, float(np.mean([a - b for a, b in zip(o["temp_c"], p["temp_c"])]))))
    if devs:
        best_td = None
        for i, (step, d) in enumerate(devs):
            suf = [x for _, x in devs[i:]]
            med_d = statistics.median(suf)
            if abs(med_d) > 0.25:
                gain = sum((x * x - (x - med_d) ** 2) for x in suf) / (TEMP_SD_C ** 2)
                if best_td is None or gain > best_td[0]:
                    best_td = (gain, step, med_d)
        if best_td is not None and best_td[0] > 9.0:
            cands.append({"fault": "temp_drift", "offset_c": best_td[2], "onset_step": best_td[1]})

    # 6. Reader saturation & Mislabeled stock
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
    if reads_o:
        top = max(reads_o.values())
        clipped = [k for k, v in reads_o.items() if abs(v - top) < 1e-9 and reads_p[k] > top + 0.015]
        if clipped:
            cands.append({"fault": "reader_saturation", "a_max": top})
    stocks = stock_wells(deck)
    ratios = [reads_o[k] / reads_p[k] for k in reads_o if k not in clipped and reads_p[k] > 0.05]
    species = [s for t in m.targets.values() for s in t.get("species", {})]
    if ratios and abs(statistics.median(ratios) - 1.0) > 0.01:
        dye = next((s for s in species if s in physchem.DYE_PARAMS), None)
        if dye in stocks:
            cands.append({"fault": "mislabeled_stock", "well": stocks[dye], "true_factor": statistics.median(ratios)})
    if phs and abs(statistics.median(phs)) > 0.01:
        dph = statistics.median(phs)
        for s, sign in (("acid", -1.0), ("base", 1.0)):
            name = next((bp[s] for bp in physchem.BUFFER_PARAMS.values() if bp[s] in species), None)
            if name in stocks:
                cands.append({"fault": "mislabeled_stock", "well": stocks[name], "true_factor": 10.0 ** (sign * dph)})

    # 7. Edge evaporation: ALWAYS propose when edge wells exist!
    survey_o = m.obs_survey["lld_heights_mm"]
    survey_p = m.ref["survey"]["lld_heights_mm"]
    plate = parse_well_ref(next(iter(m.targets)))[0]
    spec = get_labware(deck["slots"][plate]["labware"])
    edge = []
    for ref_w in m.targets:
        _, name = parse_well_ref(ref_w)
        row, col = ord(name[0]) - 65, int(name[1:])
        if row in (0, spec.rows - 1) or col in (1, spec.cols):
            edge.append(ref_w)
    if edge:
        unit = {"fault": "edge_evaporation", "plate": plate, "wells": sorted(edge), "k_evap": 1.0}
        st = m._run([unit])
        pred_unit = [survey_p[w] - liquid_height_mm(spec, st.well(w).vol_ul) for w in edge if survey_p[w] > 0]
        obs_loss = [survey_p[w] - survey_o[w] for w in edge if survey_p[w] > 0]
        denom = sum(p * p for p in pred_unit)
        k0 = max(0.05, min(450.0, sum(o * p for o, p in zip(obs_loss, pred_unit)) / denom)) if denom > 1e-12 else 10.0
        cands.append(dict(unit, k_evap=k0))

    return cands


def _uf_estimate(m: GaussianModel, others: Sequence[Mapping[str, Any]], f: Mapping[str, Any], fast: bool = False):
    c = float(f["vol_ul"])

    def fn(v: float) -> float:
        return m.loglik([*others, dict(f, vol_ul=float(v))])

    if fast:
        lo = max(1.0, c - 20.0)
        hi = c + 20.0
        grid = np.linspace(lo, hi, 21)
    else:
        lo = max(1.0, 0.5 * c - 60.0)
        hi = 1.5 * c + 60.0
        grid = np.arange(lo, hi, 0.5)
    lls = np.array([fn(v) for v in grid])
    peaks = [
        i for i in range(len(grid))
        if (i == 0 or lls[i] >= lls[i - 1]) and (i == len(grid) - 1 or lls[i] >= lls[i + 1])
    ]
    peaks = sorted(peaks, key=lambda i: -lls[i])[:5]
    best = None
    for i in peaks:
        r = minimize_scalar(lambda v: -fn(v), bounds=(max(0.5, grid[i] - 0.5), grid[i] + 0.5), method="bounded", options={"xatol": 1e-3})
        if best is None or -r.fun > best[0]:
            best = (-float(r.fun), float(r.x))
    return best


def _refine_evap_given_others(m: GaussianModel, others: Sequence[Mapping[str, Any]], f: Mapping[str, Any]):
    """Estimate k_evap directly from survey residual given others, then fine-tune over [0.05, 500]."""
    def fn(v: float) -> float:
        return m.loglik([*others, dict(f, k_evap=float(v))])

    grid = np.geomspace(0.05, 500.0, 25)
    c = float(f["k_evap"])
    if 0.05 <= c <= 500.0:
        grid = np.unique(np.concatenate([grid, [c]]))
    lls = [fn(v) for v in grid]
    i = int(np.argmax(lls))
    lo = float(grid[max(0, i - 1)])
    hi = float(grid[min(len(grid) - 1, i + 1)])
    if hi <= lo:
        return (float(lls[i]), float(grid[i]))
    r = minimize_scalar(lambda v: -fn(v), bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
    if -r.fun >= lls[i]:
        return (-float(r.fun), float(r.x))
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
        grid = np.unique(np.concatenate([np.linspace(0.80, 1.20, 17), np.linspace(max(0.75, c - 0.05), min(1.25, c + 0.05), 9)]))
    elif ft == "partial_clog":
        grid = np.unique(np.concatenate([np.linspace(0.45, 0.99, 15), np.linspace(max(0.35, c - 0.08), min(0.995, c + 0.08), 9)]))
    elif ft == "mislabeled_stock":
        grid = np.unique(np.concatenate([np.linspace(0.55, 1.55, 17), c * np.linspace(0.9, 1.1, 9)]))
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
    r = minimize_scalar(lambda v: -fn(v), bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    if -r.fun >= lls[i]:
        return (-float(r.fun), float(r.x))
    return (float(lls[i]), float(grid[i]))


def _refine_discrete(m: GaussianModel, others: Sequence[Mapping[str, Any]], f: Mapping[str, Any]):
    """Refine discrete onset_step (partial_clog / temp_drift) or z_mm window (air_aspiration)."""
    ft = f["fault"]
    best_ll = m.loglik([*others, f])
    best_f = dict(f)

    if ft == "air_aspiration":
        src = f["well"]
        st_o = m._run(others)
        pred_o = m._predict_from(st_o)["records"]
        steps = [s for s in sorted(m.obs) if m.obs[s].get("op") == "aspirate" and m.obs[s].get("tip_present") and m.obs[s].get("src") == src]
        hs = [pred_o[s]["lld_height_mm"] for s in steps if s in pred_o]
        if hs:
            cand_zs = [hs[0] + 0.25] + [0.5 * (hs[i] + hs[i - 1]) for i in range(1, len(hs))] + [hs[-1] - 0.1]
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
        # Find the segment containing cur_onset (or all aspirate steps for this mount if small)
        segs = [steps for mnt, steps in T._segments(m.obs) if mnt == mount and steps]
        cand_steps = []
        for steps in segs:
            if cur_onset in steps:
                cand_steps = steps
                break
        if not cand_steps and segs:
            cand_steps = [s for steps in segs for s in steps]
        for s in cand_steps:
            if s == cur_onset:
                continue
            f_try = dict(f, onset_step=int(s))
            ll = m.loglik([*others, f_try])
            if ll > best_ll + 1e-6:
                best_ll = ll
                best_f = f_try
        return best_ll, best_f

    if ft == "temp_drift":
        cur_onset = int(f["onset_step"])
        t_steps = [s for s in sorted(m.obs) if m.obs[s].get("temp_c")]
        if cur_onset in t_steps:
            idx = t_steps.index(cur_onset)
            for s in t_steps[max(0, idx - 2): min(len(t_steps), idx + 3)]:
                if s == cur_onset:
                    continue
                f_try = dict(f, onset_step=int(s))
                ll = m.loglik([*others, f_try])
                if ll > best_ll + 1e-6:
                    best_ll = ll
                    best_f = f_try
        return best_ll, best_f

    return best_ll, best_f


def _refine_hyp(m: GaussianModel, hyp: list[dict[str, Any]], joint_nm: bool = True, passes: int = 2, fast: bool = False) -> tuple[float, list[dict[str, Any]]]:
    hyp = [dict(h) for h in hyp]
    for _ in range(passes):
        changed = False
        for j, h in enumerate(hyp):
            others = [g for q, g in enumerate(hyp) if q != j]
            cur_ll = m.loglik(hyp)
            if h["fault"] in ("air_aspiration", "partial_clog", "temp_drift"):
                dll, df = _refine_discrete(m, others, h)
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

    # Joint Nelder-Mead over continuous parameters when >= 2 continuous faults (e.g. clog+cal, mislab+cal)
    cont_idxs = [j for j, h in enumerate(hyp) if h["fault"] in CONT_BOUNDS]
    if joint_nm and len(cont_idxs) >= 2:
        x0 = np.array([float(hyp[j][CONT_KEYS[hyp[j]["fault"]]]) for j in cont_idxs], dtype=float)
        bounds = [CONT_BOUNDS[hyp[j]["fault"]] for j in cont_idxs]
        base_ll = m.loglik(hyp)

        def obj(vec: np.ndarray) -> float:
            trial = [dict(h) for h in hyp]
            for val, j, (lo, hi) in zip(vec, cont_idxs, bounds):
                if val < lo or val > hi:
                    return 1e12
                trial[j][CONT_KEYS[trial[j]["fault"]]] = float(val)
            ll = m.loglik(trial)
            return -ll if math.isfinite(ll) else 1e12

        # Initial simplex with sensible step sizes
        steps = np.array([max(abs(v) * 0.04, 0.015 if hyp[j]["fault"] != "edge_evaporation" else 2.0) for v, j in zip(x0, cont_idxs)])
        simplex = np.tile(x0, (len(x0) + 1, 1))
        for k_i in range(len(x0)):
            simplex[k_i + 1, k_i] = np.clip(x0[k_i] + steps[k_i], bounds[k_i][0], bounds[k_i][1])
        res = minimize(obj, x0, method="Nelder-Mead", options={"initial_simplex": simplex, "maxiter": 60, "xatol": 1e-4, "fatol": 1e-3})
        if -res.fun > base_ll + 1e-5:
            for val, j in zip(res.x, cont_idxs):
                hyp[j][CONT_KEYS[hyp[j]["fault"]]] = float(val)

    return m.loglik(hyp), hyp


def search_recovery(item: Mapping[str, Any], max_faults: int = MAX_FAULTS, max_sim_calls: int = 200000):
    pub = public_recovery_item(item)
    m = GaussianModel(pub, max_sim_calls)
    max_faults = max(0, int(max_faults))
    if max_faults == 0:
        return [], m
    cands = propose_candidates(m)

    # Level 1: refine all single-fault candidates
    l1_list: list[tuple[float, dict[str, Any]]] = []
    for h in cands:
        ll, h_ref = _refine_hyp(m, [h], joint_nm=False)
        l1_list.append((ll, h_ref[0]))

    # Deduplicate by _key
    dedup: dict[tuple, tuple[float, dict[str, Any]]] = {}
    for ll, h in l1_list:
        k = _key(h)
        if k not in dedup or ll > dedup[k][0]:
            dedup[k] = (ll, h)
    pool = sorted(dedup.values(), key=lambda t: -t[0])[:12]

    best_score = -math.inf
    best_hyp: list[dict[str, Any]] = []
    for ll, h in pool:
        sc = ll - FAULT_PENALTY
        if sc > best_score:
            best_score, best_hyp = sc, [h]

    all_hyps: list[tuple[float, list[dict[str, Any]]]] = [(ll - FAULT_PENALTY, [h]) for ll, h in pool]

    p2 = pool[:9]
    l2_results: list[tuple[float, list[dict[str, Any]]]] = []
    if max_faults >= 2:
        for i in range(len(p2)):
            for j in range(i + 1, len(p2)):
                hyp = [dict(p2[i][1]), dict(p2[j][1])]
                if _key(hyp[0]) == _key(hyp[1]):
                    continue
                same_mount_cc = (
                    {hyp[0]["fault"], hyp[1]["fault"]} == {"partial_clog", "pipette_cal_offset"}
                    and hyp[0].get("pipette") == hyp[1].get("pipette")
                )
                ll, hyp_ref = _refine_hyp(m, hyp, joint_nm=same_mount_cc, passes=2 if same_mount_cc else 1, fast=True)
                sc = ll - 2 * FAULT_PENALTY
                l2_results.append((ll, hyp_ref))
                all_hyps.append((sc, hyp_ref))

    if max_faults >= 3:
        l2_results.sort(key=lambda t: -t[0])
        seen_triples: set[tuple] = set()
        for _, pair in l2_results[:6]:
            pair_keys = {_key(h) for h in pair}
            for _, h3 in p2:
                k3 = _key(h3)
                if k3 in pair_keys:
                    continue
                tkey = tuple(sorted(pair_keys | {k3}))
                if tkey in seen_triples:
                    continue
                seen_triples.add(tkey)
                hyp = [dict(pair[0]), dict(pair[1]), dict(h3)]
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
        ll, hyp_ref = _refine_hyp(m, hyp, joint_nm=True, passes=2, fast=False)
        sc = ll - len(hyp_ref) * FAULT_PENALTY
        if sc > best_score + 1e-9:
            best_score, best_hyp = sc, hyp_ref

    return best_hyp, m


def solve_recovery(item: Mapping[str, Any]) -> dict[str, Any]:
    faults, m = search_recovery(item)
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


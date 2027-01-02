"""Recovery Benchmark v2 observable generator.

Adds realistic, independent public laboratory observables to existing Skill-2
recovery items under item["input"]["v2_observables"] while keeping every v1
input field and the strict verifier completely unchanged:

1. stock_assays: independent pre-run concentration assay (1% RSD) for every
   labelled solute in every deck stock well (provided for every item).
2. evap_blank: an 8-well 96-well-geometry water reference strip sharing the
   plate-edge environment on the temperature module, weighed before a 300 s
   pre-run hold at setpoint, at protocol start, and at failure_step
   (independent Gaussian balance noise, sigma = 0.08 mg per weighing).
3. pipette_cal_check: pre-run gravimetric calibration check (3 replicate
   dispenses with a fresh tip, unaffected by later clogs, sigma = 0.08 mg)
   for every mounted pipette.
4. physical_constants: published physical constants (buffer pKa values and
   dpka0_dT = 0.0, Antoine water constants, nominal evaporation flux, well
   area, gravimetric density, and sensor noise standard deviations).

Noise is generated deterministically from SeedSequence([202, seed, 0x7632])
with a fixed number of random draws per observable, independent of v1 noise
and independent of the hidden fault state.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from labpt.showcase import physchem
from labpt.showcase.labware import delivered_volume_ul, get_labware, get_pipette, parse_well_ref
from labpt.showcase.skill2_recovery.faults import GRAV_DENSITY_MG_PER_UL, run_protocol
from labpt.showcase.skill2_recovery.telemetry import (
    ABS_SD,
    GRAV_SD_MG,
    LLD_SD_MM,
    PH_SD,
    PRESSURE_REL_SD,
    SURVEY_SD_MM,
    TEMP_SD_C,
)

STOCK_ASSAY_REL_SD = 0.01
BLANK_N_WELLS = 8
BLANK_INIT_VOL_UL = 350.0
BLANK_PRE_HOLD_S = 300.0
BLANK_LABWARE = "corning_96_wellplate_360ul"
BLANK_WELL_AREA_MM2 = float(get_labware(BLANK_LABWARE).well_area_mm2)
BALANCE_SD_MG = float(GRAV_SD_MG)

PIP_CHECK_VOL_UL: dict[str, float] = {
    "p20_single": 10.0,
    "p300_single": 100.0,
    "p1000_single": 500.0,
}
PIP_CHECK_REPS = 3


def published_physical_constants() -> dict[str, Any]:
    bufs: dict[str, dict[str, Any]] = {}
    for name, bp in physchem.BUFFER_PARAMS.items():
        entry = dict(bp)
        entry["dpka0_dT"] = 0.0
        bufs[name] = entry
    return {
        "buffer_params": bufs,
        "antoine_water": dict(physchem.ANTOINE_WATER),
        "evap_flux_ul_per_mm2_s_25c": float(physchem.EVAP_FLUX_UL_PER_MM2_S_25C),
        "grav_density_mg_per_ul": float(GRAV_DENSITY_MG_PER_UL),
        "blank_well_area_mm2": BLANK_WELL_AREA_MM2,
        "sensor_noise": {
            "stock_assay_rel_sd": STOCK_ASSAY_REL_SD,
            "balance_sd_mg": BALANCE_SD_MG,
            "pressure_rel_sd": float(PRESSURE_REL_SD),
            "lld_sd_mm": float(LLD_SD_MM),
            "grav_sd_mg": float(GRAV_SD_MG),
            "abs_sd": list(ABS_SD),
            "ph_sd": float(PH_SD),
            "temp_sd_c": float(TEMP_SD_C),
            "survey_sd_mm": float(SURVEY_SD_MM),
        },
    }


def sim_blank_losses_mg(
    k_evap: float,
    setpoint_c: float,
    trace_steps: list[Mapping[str, Any]],
) -> tuple[float, float]:
    """Return (pre_hold_loss_mg, run_loss_mg) for the 8-well evaporation blank."""
    if k_evap <= 0.0:
        return 0.0, 0.0
    vol_rem = BLANK_INIT_VOL_UL
    pre_ul = min(
        vol_rem,
        physchem.antoine_evaporation_ul(
            BLANK_WELL_AREA_MM2, setpoint_c, BLANK_PRE_HOLD_S, 1.0, k_evap
        ),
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
            physchem.antoine_evaporation_ul(BLANK_WELL_AREA_MM2, t_c, dt, 1.0, k_evap),
        )
        vol_rem -= loss
        run_ul += loss
    scale = BLANK_N_WELLS * GRAV_DENSITY_MG_PER_UL
    return pre_ul * scale, run_ul * scale


def add_v2_observables(item: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a v1 recovery item with input.v2_observables added."""
    out = copy.deepcopy(dict(item))
    inp = out["input"]
    faults = out["hidden"]["faults"]
    seed = int(out["seed"])

    ss = np.random.SeedSequence([202, seed, 0x7632])
    s_assay, s_blank, s_pip, _ = ss.spawn(4)
    rng_assay = np.random.default_rng(s_assay)
    rng_blank = np.random.default_rng(s_blank)
    rng_pip = np.random.default_rng(s_pip)

    mislabel_by_well: dict[str, float] = {}
    cal_by_pip: dict[str, float] = {}
    k_evap = 0.0
    for f in faults:
        kind = f["fault"]
        if kind == "mislabeled_stock":
            slot, well = parse_well_ref(f["well"])
            mislabel_by_well[f"{slot}:{well}"] = float(f["true_factor"])
        elif kind == "pipette_cal_offset":
            cal_by_pip[str(f["pipette"])] = float(f["factor"])
        elif kind == "edge_evaporation":
            k_evap = float(f["k_evap"])

    deck = inp["deck_initial"]["deck"]
    stock_assays: dict[str, dict[str, dict[str, float]]] = {}
    for slot in sorted(deck["slots"], key=str):
        scfg = deck["slots"][slot]
        contents = scfg.get("contents") or {}
        for well_name in sorted(contents):
            wcfg = contents[well_name]
            species_raw = wcfg.get("species") or {}
            if not species_raw:
                continue
            unit = wcfg.get("unit", "mM")
            comp_mM = physchem.composition_to_mM(dict(species_raw), unit)
            ref = f"{slot}:{parse_well_ref(f'{slot}:{well_name}')[1]}"
            factor = mislabel_by_well.get(ref, 1.0)
            well_assays: dict[str, dict[str, float]] = {}
            for sp in sorted(comp_mM):
                c_label = float(comp_mM[sp])
                if c_label <= 0.0:
                    continue
                z = float(rng_assay.standard_normal())
                c_true = c_label * factor
                measured = c_true * math.exp(STOCK_ASSAY_REL_SD * z)
                well_assays[sp] = {
                    "label_mM": round(c_label, 6),
                    "measured_mM": round(measured, 6),
                }
            if well_assays:
                stock_assays[ref] = well_assays

    setpoint = float(inp["temp_setpoint_c"])
    cfg = {
        "deck": deck,
        "pipettes": inp["deck_initial"]["pipettes"],
        "tipracks": inp["deck_initial"]["tipracks"],
    }
    true_state = run_protocol(
        cfg, inp["protocol"]["actions"], faults, max_primitives=int(inp["failure_step"])
    ).state
    pre_loss_mg, run_loss_mg = sim_blank_losses_mg(k_evap, setpoint, true_state.trace)
    m0 = BLANK_N_WELLS * BLANK_INIT_VOL_UL * GRAV_DENSITY_MG_PER_UL
    e_pre, e_start, e_end = (float(x) for x in rng_blank.standard_normal(3))
    evap_blank = {
        "n_wells": BLANK_N_WELLS,
        "labware": BLANK_LABWARE,
        "well_area_mm2": BLANK_WELL_AREA_MM2,
        "init_vol_ul": BLANK_INIT_VOL_UL,
        "pre_hold_s": BLANK_PRE_HOLD_S,
        "t_end_s": round(float(true_state.clock_s), 5),
        "balance_sd_mg": BALANCE_SD_MG,
        "mass_pre_mg": round(m0 + BALANCE_SD_MG * e_pre, 5),
        "mass_start_mg": round(m0 - pre_loss_mg + BALANCE_SD_MG * e_start, 5),
        "mass_end_mg": round(m0 - pre_loss_mg - run_loss_mg + BALANCE_SD_MG * e_end, 5),
    }

    pipettes = inp["deck_initial"]["pipettes"]
    pipette_cal_check: dict[str, dict[str, Any]] = {}
    for mount in sorted(pipettes):
        model_name = pipettes[mount]
        spec = get_pipette(model_name)
        vol_ul = PIP_CHECK_VOL_UL[spec.name]
        v_nom = delivered_volume_ul(spec, vol_ul)
        cal = cal_by_pip.get(mount, 1.0)
        zs = rng_pip.standard_normal(PIP_CHECK_REPS)
        gravs = [
            round(v_nom * cal * GRAV_DENSITY_MG_PER_UL + BALANCE_SD_MG * float(z), 5)
            for z in zs
        ]
        pipette_cal_check[mount] = {
            "pipette_model": spec.name,
            "vol_requested_ul": vol_ul,
            "n_reps": PIP_CHECK_REPS,
            "balance_sd_mg": BALANCE_SD_MG,
            "grav_mg": gravs,
        }

    inp["v2_observables"] = {
        "version": "recovery_v2",
        "stock_assays": stock_assays,
        "evap_blank": evap_blank,
        "pipette_cal_check": pipette_cal_check,
        "physical_constants": published_physical_constants(),
    }
    return out

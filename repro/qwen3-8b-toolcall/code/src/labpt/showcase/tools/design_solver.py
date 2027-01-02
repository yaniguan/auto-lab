"""Observable-only design solver exposed as the tool ``solve_design``.

The solver reads only the public part of an item (``public_item``: id, skill,
split, seed, input). It never reads ``hidden``, ``oracle_output``,
``teacher_output``, or any stored reference.

Electrolyte items use the previous solver: multi-start MAP fit,
importance-resampled posterior, and a greedy batch that covers as many
posterior draws as possible (kept below as ``_solve_design_posterior_cover``).

Indicator-assay items use a solver built around the structure of the assay:
1. Two-stage tensor-grid quadrature of the posterior over the assay
   parameters (pKa0, band shift, log eps_acid, log eps_base, and dpka_dT when
   temperature is active). The grid evaluates the exact model, so censored
   points past the absorbance cliff, the kink in |eps_b - eps_a|, and the two
   wavelength branches are represented without a single-mode approximation.
2. A heteroscedastic Student-t marginal likelihood: the noise scale is
   integrated out with a Jeffreys prior and the heteroscedastic factor is
   marginalized over a small grid, instead of a plug-in noise estimate.
3. For every posterior cell, the exact lattice optimum. The assay response
   factorizes so the best path length times concentration has a closed form;
   the remaining factors are enumerated over the feasible lattice.
4. Candidate batch points are the right endpoints of the per-cell tolerance
   intervals (interval stabbing), which include compromise points that cover
   several posterior cells at once. The batch maximizes posterior-weighted
   coverage, solved by weighted greedy selection and by a MILP (HiGHS); the
   better of the two is kept.
"""
from __future__ import annotations

import math
from typing import Any
from collections.abc import Mapping

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

from ..labware import get_pipette
from ..skill3_design.landscapes import (
    IndicatorAssayLandscape,
    LN10,
    _gauss_bands,
    davies_term,
    debye_huckel_a_vec,
    make_landscape,
)
from ..skill3_design.teacher import estimate_noise, fit_parameters, observations, public_item


def _h_pen(u: np.ndarray, a_lo: float, a_hi: float) -> np.ndarray:
    return u * np.exp(
        -((np.maximum(0.0, u - a_hi) / 0.10) ** 2)
        - ((np.maximum(0.0, a_lo - u) / 0.03) ** 2)
    )


def _u_star(a_hi: float) -> float:
    return 0.5 * (a_hi + math.sqrt(a_hi * a_hi + 2.0 * 0.10 * 0.10))


def _build_h_inverse_tables(a_lo: float, a_hi: float, n_pts: int = 4096):
    us = _u_star(a_hi)
    h_max = float(_h_pen(np.array([us]), a_lo, a_hi)[0])
    u_left = np.linspace(0.0, us, n_pts)
    h_left = _h_pen(u_left, a_lo, a_hi)
    # h_left is strictly increasing on [0, us] (except tiny dip? Let's enforce monotonicity via cummax)
    h_left = np.maximum.accumulate(h_left)
    u_right = np.linspace(us, a_hi + 0.6, n_pts)
    h_right = _h_pen(u_right, a_lo, a_hi)
    # h_right is strictly decreasing on [us, a_hi+0.6], so reverse for np.interp
    u_right_rev = u_right[::-1]
    h_right_rev = np.maximum.accumulate(h_right[::-1])
    return us, h_max, (h_left, u_left), (h_right_rev, u_right_rev)


def _eval_tensor_posterior(
    land: IndicatorAssayLandscape,
    X: np.ndarray,
    y: np.ndarray,
    pka_grid: np.ndarray,
    sh_grid: np.ndarray,
    lea_grid: np.ndarray,
    leb_grid: np.ndarray,
    dpka_grid: np.ndarray | None = None,
    h_vals: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
):
    """Evaluate exact log-posterior on tensor grid using Student-t heteroscedastic marginal likelihood."""
    cols = land.columns(X)
    ionic, _, _ = land._ionic_and_ph(cols)
    temp = cols["temp_c"]
    ph = cols["buffer_pH"]
    lam = cols["wavelength_nm"]
    c = land.consts
    a_lo, a_hi = float(c["a_linear"][0]), float(c["a_linear"][1])
    off = -3.0 * debye_huckel_a_vec(temp) * davies_term(ionic)
    dT = temp - 25.0
    path = cols["fill_vol_ul"] / land.plate.well_area_mm2 / 10.0
    lc = path * cols["indicator_mM"] * 1e-3
    window = np.exp(-0.5 * ((ph - c["target_ph"]) / c["ph_window"]) ** 2)
    n_obs = len(y)

    # Precompute Gaussian bands for each shift in sh_grid: shape (Gs, n_obs)
    Ga = np.array([_gauss_bands(c["acid_bands"], lam, float(s)) for s in sh_grid], dtype=np.float64)
    Gb = np.array([_gauss_bands(c["base_bands"], lam, float(s)) for s in sh_grid], dtype=np.float64)

    # Gamma grid: (Glea * Gleb, 2)
    ea_vals = np.exp(lea_grid)
    eb_vals = np.exp(leb_grid)
    EA, EB = np.meshgrid(ea_vals, eb_vals, indexing="ij")
    G_mat = np.stack([EA.ravel(), EB.ravel()], axis=0)  # (2, Gg)
    Gg = G_mat.shape[1]

    # Prior on (lea, leb)
    pnames = list(land.param_names)
    mu0 = dict(zip(pnames, land.prior_mean))
    s0 = dict(zip(pnames, land.prior_std))

    LEA, LEB = np.meshgrid(lea_grid, leb_grid, indexing="ij")
    lp_g = (
        -0.5 * ((LEA.ravel() - mu0["log_eps_acid"]) / s0["log_eps_acid"]) ** 2
        - 0.5 * ((LEB.ravel() - mu0["log_eps_base"]) / s0["log_eps_base"]) ** 2
    )
    lp_pk = -0.5 * ((pka_grid - mu0["pka0"]) / s0["pka0"]) ** 2
    if "band_shift_nm" in mu0:
        lp_sh = -0.5 * ((sh_grid - mu0["band_shift_nm"]) / s0["band_shift_nm"]) ** 2
    else:
        lp_sh = np.zeros_like(sh_grid)

    if dpka_grid is None:
        dpka_list = [float(c.get("dpka_dT_default", 0.0))]
        lp_dpka = np.array([0.0])
    else:
        dpka_list = dpka_grid.tolist()
        lp_dpka = -0.5 * ((dpka_grid - mu0["dpka_dT"]) / s0["dpka_dT"]) ** 2

    Gp = len(pka_grid)
    Gs = len(sh_grid)
    Gd = len(dpka_list)
    logpost = np.empty((Gd, Gp, Gs, Gg), dtype=np.float64)

    y_row = y[None, :, None]  # (1, n_obs, 1)
    y_max = max(float(np.max(y)), 1e-9)
    h_arr = np.array(h_vals, dtype=np.float64)

    for id_idx, dpka_val in enumerate(dpka_list):
        off_t = off + dpka_val * dT  # (n_obs,)
        # fb: (Gp, n_obs)
        fb = 1.0 / (1.0 + 10.0 ** (pka_grid[:, None] + off_t[None, :] - ph[None, :]))
        fa = 1.0 - fb
        fafb = fa * fb

        for ip in range(Gp):
            # U: (Gs, n_obs, 2), V: (Gs, n_obs, 2)
            # A = lc * (fa * ea * Ga + fb * eb * Gb)
            u0 = lc[None, :] * fa[ip][None, :] * Ga  # (Gs, n_obs)
            u1 = lc[None, :] * fb[ip][None, :] * Gb  # (Gs, n_obs)
            # sens_coeff = lc * LN10 * fafb * window
            sc = (lc * LN10 * fafb[ip] * window)[None, :]  # (1, n_obs)
            v0 = -sc * Ga
            v1 = sc * Gb

            # A: (Gs, n_obs, Gg)
            A = u0[:, :, None] * G_mat[0][None, None, :] + u1[:, :, None] * G_mat[1][None, None, :]
            S = np.abs(v0[:, :, None] * G_mat[0][None, None, :] + v1[:, :, None] * G_mat[1][None, None, :])
            pen = np.exp(
                -((np.maximum(0.0, A - a_hi) / 0.10) ** 2)
                - ((np.maximum(0.0, a_lo - A) / 0.03) ** 2)
            )
            F = S * pen  # (Gs, n_obs, Gg)
            R = F - y_row  # (Gs, n_obs, Gg)

            # Approximate u_i = clip(F / max(F_max, y_max), 0, 1)
            f_scale = np.maximum(np.max(F, axis=1, keepdims=True), y_max)
            u_het = np.clip(F / f_scale, 0.0, 1.0)

            # Marginalize over h_vals with Jeffreys prior on sigma0:
            # p(y | theta, h) propto prod_i (1 + h u_i)^(-1) * (sum_i r_i^2 / (1 + h u_i)^2)^(-n_obs/2)
            # Add tiny floor to Q to prevent log(0) when n_obs is small
            q_floor = (1e-4 * y_max) ** 2 * n_obs
            ll_acc = None
            for hv in h_arr:
                if hv == 0.0:
                    Q = np.sum(R * R, axis=1) + q_floor
                    ll_h = -0.5 * n_obs * np.log(Q)
                else:
                    w_h = 1.0 + hv * u_het
                    Q = np.sum((R / w_h) ** 2, axis=1) + q_floor
                    ll_h = -np.sum(np.log(w_h), axis=1) - 0.5 * n_obs * np.log(Q)
                if ll_acc is None:
                    ll_acc = ll_h
                else:
                    ll_acc = np.logaddexp(ll_acc, ll_h)
            ll_acc -= math.log(len(h_arr))
            logpost[id_idx, ip] = ll_acc + lp_dpka[id_idx] + lp_pk[ip] + lp_sh[:, None] + lp_g[None, :]

    return logpost


def _build_z_feasible_table(land: IndicatorAssayLandscape):
    """Build exact feasible lattice grouped by z = (buffer_pH, nacl_M, wavelength_nm, temp_c)."""
    fmap = {f.name: f for f in land.factors}
    z_names = ["buffer_pH", "nacl_M", "wavelength_nm", "temp_c"]
    lv_names = ["indicator_mM", "fill_vol_ul"]

    def levels_of(name: str) -> np.ndarray:
        if name in fmap:
            return fmap[name].levels()
        return np.array([float(land.fixed[name])], dtype=float)

    ph_lv = levels_of("buffer_pH")
    na_lv = levels_of("nacl_M")
    la_lv = levels_of("wavelength_nm")
    t_lv = levels_of("temp_c")
    c_lv = levels_of("indicator_mM")
    v_lv = levels_of("fill_vol_ul")

    # Build z grid (excluding wavelength first since feasibility doesn't depend on wavelength!)
    PH, NA, TT = np.meshgrid(ph_lv, na_lv, t_lv, indexing="ij")
    ph_flat = PH.ravel()
    na_flat = NA.ravel()
    t_flat = TT.ravel()
    n_zt = len(ph_flat)

    # Check stock compilability algebraically (exact match to land.check_stock_compilable):
    # Compute ionic & f_base & acetate on the (ph, na, t) grid
    dummy_cols = {
        "buffer_pH": ph_flat,
        "nacl_M": na_flat,
        "temp_c": t_flat,
    }
    ionic, f_base, acetate = land._ionic_and_ph(dummy_cols)
    s = land.stocks
    btot = land.consts["buffer_total_mM"]
    acid_c = np.where(acetate, s["acetate_acid"]["conc_mM"], s["phosphate_acid"]["conc_mM"])
    base_c = np.where(acetate, s["acetate_base"]["conc_mM"], s["phosphate_base"]["conc_mM"])

    # Ratios per unit fill_vol_ul:
    k_acid = btot * (1.0 - f_base) / acid_c  # (n_zt,)
    k_base = btot * f_base / base_c          # (n_zt,)
    k_salt = na_flat * 1e3 / s["salt"]["conc_mM"]  # (n_zt,)
    k_ind_vals = c_lv / s["indicator"]["conc_mM"]  # (n_c,)

    # Pipette min volume check:
    min_ul = min(get_pipette(p).min_ul for p in land.pipettes)
    max_well_ul = float(land.plate.max_vol_ul)
    vol_tol = 1e-6

    # Check each (c, v) pair against each zt:
    # Actually we can verify via land.compilable_mask on a small test, or do exact vectorized check!
    # For each zt, feasible (c, v) must satisfy:
    #   v <= max_well_ul + vol_tol
    #   each nonzero stock vol >= min_ul - vol_tol
    #   water = v - (v_ind + v_acid + v_base + v_salt) >= -vol_tol
    #   if water > vol_tol: water >= min_ul - vol_tol
    # Let's vectorize over (n_c, n_v) -> M_cv pairs!
    CC, VV = np.meshgrid(c_lv, v_lv, indexing="ij")
    c_flat = CC.ravel()
    v_flat = VV.ravel()
    k_ind_flat = c_flat / s["indicator"]["conc_mM"]
    L_flat = (v_flat / land.plate.well_area_mm2 / 10.0) * c_flat * 1e-3
    order_L = np.argsort(L_flat)
    c_flat = c_flat[order_L]
    v_flat = v_flat[order_L]
    k_ind_flat = k_ind_flat[order_L]
    L_flat = L_flat[order_L]

    # Filter v_flat <= max_well_ul + vol_tol and (v_ind == 0 or v_ind >= min_ul - vol_tol)
    v_ind = k_ind_flat * v_flat
    cv_ok = (v_flat <= max_well_ul + vol_tol) & ((v_ind <= vol_tol) | (v_ind >= min_ul - vol_tol))
    c_flat = c_flat[cv_ok]
    v_flat = v_flat[cv_ok]
    k_ind_flat = k_ind_flat[cv_ok]
    L_flat = L_flat[cv_ok]

    # Now for each zt, compute which indices in (c_flat, v_flat) are feasible:
    # Broadcast (n_zt, n_cv) — wait if n_zt=3000 and n_cv=5000, that's 15M bools (~15MB), super fast!
    # Even better, factorize by v_lv! Usually n_v is small (1 to 31) and n_c is ~100-300.
    # Let's check v_acid, v_base, v_salt which depend ONLY on (zt, v), NOT on c!
    # For each (zt, v):
    va = k_acid[:, None] * v_lv[None, :]
    vb = k_base[:, None] * v_lv[None, :]
    vs = k_salt[:, None] * v_lv[None, :]
    zt_v_ok = (
        (v_lv[None, :] <= max_well_ul + vol_tol)
        & ((va <= vol_tol) | (va >= min_ul - vol_tol))
        & ((vb <= vol_tol) | (vb >= min_ul - vol_tol))
        & ((vs <= vol_tol) | (vs >= min_ul - vol_tol))
    )
    # Remaining room for indicator + water:
    rem_v = v_lv[None, :] - (va + vb + vs)  # (n_zt, n_v)
    # For each (c, v) in sorted L_flat: we know its index iv in v_lv!
    v_to_idx = {float(vv): i for i, vv in enumerate(v_lv)}
    iv_of_cv = np.array([v_to_idx[float(vv)] for vv in v_flat], dtype=np.int32)
    vind_of_cv = k_ind_flat * v_flat  # (n_cv,)

    # Store per-zt feasible mask? Or store exact upper bound on v_ind for each (zt, v):
    # water = rem_v[zt, iv] - v_ind. Need water >= -vol_tol AND (water <= vol_tol or water >= min_ul - vol_tol).
    # That means: v_ind <= rem_v - min_ul + vol_tol OR abs(v_ind - rem_v) <= vol_tol.
    # Let's build exact per-zt feasible L arrays ONLY for zt that have at least one feasible (c, v)!
    # To keep memory/time tiny: only build full mask for zt in top window or compute on the fly!
    # Wait: how big is n_zt? ph_lv <= 61, na_lv <= 51, t_lv = 1 (ID) -> n_zt <= 3111!
    # And n_cv <= 300 * 30 = 9000 -> 3111 * 9000 = 28M bools (~28MB, 20ms in numpy)!
    # Let's check sizes dynamically so OOD (t_lv = 31) stays fast too!
    return {
        "ph_flat": ph_flat,
        "na_flat": na_flat,
        "t_flat": t_flat,
        "ionic": ionic,
        "la_lv": la_lv,
        "c_flat": c_flat,
        "v_flat": v_flat,
        "L_flat": L_flat,
        "iv_of_cv": iv_of_cv,
        "vind_of_cv": vind_of_cv,
        "zt_v_ok": zt_v_ok,
        "rem_v": rem_v,
        "min_ul": min_ul,
        "vol_tol": vol_tol,
        "a_dh": debye_huckel_a_vec(t_flat),
        "dav": davies_term(ionic),
        "window": np.exp(-0.5 * ((ph_flat - land.consts["target_ph"]) / land.consts["ph_window"]) ** 2),
    }


def _feasible_cv_mask_for_zt(tbl: dict[str, Any], zt_idx: int) -> np.ndarray:
    iv = tbl["iv_of_cv"]
    ok_v = tbl["zt_v_ok"][zt_idx, iv]
    water = tbl["rem_v"][zt_idx, iv] - tbl["vind_of_cv"]
    tol = tbl["vol_tol"]
    min_ul = tbl["min_ul"]
    return ok_v & (water >= -tol) & ((water <= tol) | (water >= min_ul - tol))


def _make_vec(land: IndicatorAssayLandscape, ph: float, na: float, la: float, t: float, c_val: float, v_val: float) -> np.ndarray:
    vals = {
        "buffer_pH": ph,
        "nacl_M": na,
        "wavelength_nm": la,
        "temp_c": t,
        "indicator_mM": c_val,
        "fill_vol_ul": v_val,
    }
    return np.array([vals[f.name] for f in land.factors], dtype=float)


def solve_indicator_assay(
    item: Mapping[str, Any],
    *,
    K: int = 320,
    tol: float = 0.048,
) -> dict[str, Any]:
    pub = public_item(item)
    inp = pub["input"]
    land = make_landscape(inp["model"])
    assert isinstance(land, IndicatorAssayLandscape)
    rng = np.random.default_rng([int(pub.get("seed", 0)) % (2**63), 7])
    X, y = observations(land, pub)

    pnames = list(land.param_names)
    mu0 = dict(zip(pnames, land.prior_mean))
    s0 = dict(zip(pnames, land.prior_std))

    # Stage 1: Coarse 4D (or 5D if dpka_dT active) tensor grid
    has_dpka = "dpka_dT" in mu0
    pka_g1 = np.linspace(mu0["pka0"] - 3.5 * s0["pka0"], mu0["pka0"] + 3.5 * s0["pka0"], 31 if has_dpka else 51)
    if "band_shift_nm" in mu0:
        sh_g1 = np.linspace(mu0["band_shift_nm"] - 3.0 * s0["band_shift_nm"], mu0["band_shift_nm"] + 3.0 * s0["band_shift_nm"], 9 if has_dpka else 13)
    else:
        sh_g1 = np.array([0.0])
    lea_g1 = np.linspace(mu0["log_eps_acid"] - 3.5 * s0["log_eps_acid"], mu0["log_eps_acid"] + 3.5 * s0["log_eps_acid"], 17 if has_dpka else 25)
    leb_g1 = np.linspace(mu0["log_eps_base"] - 3.5 * s0["log_eps_base"], mu0["log_eps_base"] + 3.5 * s0["log_eps_base"], 17 if has_dpka else 25)
    dpka_g1 = (
        np.linspace(mu0["dpka_dT"] - 3.0 * s0["dpka_dT"], mu0["dpka_dT"] + 3.0 * s0["dpka_dT"], 5)
        if has_dpka
        else None
    )

    lp1 = _eval_tensor_posterior(land, X, y, pka_g1, sh_g1, lea_g1, leb_g1, dpka_g1)
    lp1_flat = lp1.ravel()
    lp1_max = float(lp1_flat.max())
    w1 = np.exp(lp1_flat - lp1_max)
    w1 /= w1.sum()

    # Stage 2: Zoom into bounding box holding 99.9% of mass
    keep_idx = np.where(lp1_flat >= lp1_max - 11.5)[0]  # exp(-11.5) ~ 1e-5
    if len(keep_idx) < 5:
        keep_idx = np.argsort(-lp1_flat)[:50]
    shape1 = lp1.shape  # (Gd, Gp, Gs, Glea*Gleb)
    id_k, ip_k, is_k, ig_k = np.unravel_index(keep_idx, shape1)
    ilea_k, ileb_k = np.divmod(ig_k, len(leb_g1))

    def zoom_grid(g: np.ndarray, idxs: np.ndarray, n_new: int) -> np.ndarray:
        if len(g) == 1:
            return g
        step = float(g[1] - g[0])
        lo = max(float(g[0]), float(g[idxs.min()]) - step)
        hi = min(float(g[-1]), float(g[idxs.max()]) + step)
        return np.linspace(lo, hi, n_new)

    pka_g2 = zoom_grid(pka_g1, ip_k, 27 if has_dpka else 45)
    sh_g2 = zoom_grid(sh_g1, is_k, (9 if has_dpka else 13) if len(sh_g1) > 1 else 1)
    lea_g2 = zoom_grid(lea_g1, ilea_k, 19 if has_dpka else 27)
    leb_g2 = zoom_grid(leb_g1, ileb_k, 19 if has_dpka else 27)
    dpka_g2 = zoom_grid(dpka_g1, id_k, 5) if dpka_g1 is not None else None

    lp2 = _eval_tensor_posterior(land, X, y, pka_g2, sh_g2, lea_g2, leb_g2, dpka_g2)
    lp2_flat = lp2.ravel()
    lp2_max = float(lp2_flat.max())
    w2 = np.exp(lp2_flat - lp2_max)
    w2 /= w2.sum()

    # Select top weighted posterior draws (stratified / top-mass + multinomial)
    # Keep top-K highest-weight cells if they capture >= 98% mass, else stratified sample K distinct cells!
    order2 = np.argsort(-w2)
    cum = np.cumsum(w2[order2])
    n_995 = int(np.searchsorted(cum, 0.995)) + 1
    if n_995 <= K:
        sel = order2[:n_995]
        weights = w2[sel].copy()
        weights /= weights.sum()
    else:
        # Stratified systematic resampling of K draws from w2 (low variance!)
        u0 = rng.uniform(0.0, 1.0 / K)
        u_sys = u0 + np.arange(K) / K
        raw_sel = np.searchsorted(cum, u_sys)
        raw_sel = np.clip(raw_sel, 0, len(order2) - 1)
        sel_cells = order2[raw_sel]
        # Aggregate duplicates into exact weights!
        sel, counts = np.unique(sel_cells, return_counts=True)
        weights = counts.astype(np.float64) / counts.sum()

    # Unpack selected theta vectors
    id_s, ip_s, is_s, ig_s = np.unravel_index(sel, lp2.shape)
    ilea_s, ileb_s = np.divmod(ig_s, len(leb_g2))
    K_eff = len(sel)

    pka_s = pka_g2[ip_s]
    sh_s = sh_g2[is_s]
    lea_s = lea_g2[ilea_s]
    leb_s = leb_g2[ileb_s]
    dpka_s = dpka_g2[id_s] if dpka_g2 is not None else np.full(K_eff, float(land.consts.get("dpka_dT_default", 0.0)))

    # MAP theta (for reporting)
    map_idx = int(order2[0])
    id_m, ip_m, is_m, ig_m = np.unravel_index(map_idx, lp2.shape)
    ilea_m, ileb_m = divmod(int(ig_m), len(leb_g2))
    th_map_dict = {
        "pka0": float(pka_g2[ip_m]),
        "log_eps_acid": float(lea_g2[ilea_m]),
        "log_eps_base": float(leb_g2[ileb_m]),
        "band_shift_nm": float(sh_g2[is_m]),
        "dpka_dT": float(dpka_g2[id_m]) if dpka_g2 is not None else float(land.consts.get("dpka_dT_default", 0.0)),
    }
    th_map = np.array([th_map_dict[k] for k in pnames], dtype=float)

    # Recipe 3: Exact global lattice optimizer over z = (pH, NaCl, temp, lambda) + closed-form L*(z; theta)
    tbl = _build_z_feasible_table(land)
    c = land.consts
    a_lo, a_hi = float(c["a_linear"][0]), float(c["a_linear"][1])
    us, h_max, (h_left, u_left), (h_right_rev, u_right_rev) = _build_h_inverse_tables(a_lo, a_hi)

    ph_flat = tbl["ph_flat"]
    t_flat = tbl["t_flat"]
    off_zt = -3.0 * tbl["a_dh"] * tbl["dav"]  # (n_zt,)
    dT_zt = t_flat - 25.0
    win_zt = tbl["window"]  # (n_zt,)
    la_lv = tbl["la_lv"]    # (n_la,)
    n_zt = len(ph_flat)
    n_la = len(la_lv)

    # Precompute feasible L arrays per zt (lazily or upfront — n_zt <= 3111 on ID)
    # To be fast even if n_zt is large (OOD), first find which zt have non-negligible window * r_max!
    # Actually on ID, n_zt is at most 61*51 = 3111; filter out zt where window < 0.05 (cannot be near-opt!)
    # Wait: could optimum have window < 0.05? Only if everything else is infeasible; keep all zt with window >= 0.01 (or all if n_zt <= 4000).
    if n_zt <= 4000:
        active_zt = np.arange(n_zt)
    else:
        active_zt = np.where(win_zt >= 0.40)[0]
        if len(active_zt) < 200:
            active_zt = np.where(win_zt >= 0.05)[0]
        if len(active_zt) > 4000:
            # Cap zt grid for memory safety by keeping highest-window points + strided temps
            stride = max(1, len(active_zt) // 3500)
            active_zt = active_zt[::stride]
        if len(active_zt) == 0:
            active_zt = np.arange(min(n_zt, 3500))

    # Precompute feasible L bounds and arrays for active_zt
    L_flat = tbl["L_flat"]
    c_flat = tbl["c_flat"]
    v_flat = tbl["v_flat"]
    zt_L_idx = []
    zt_L_arr = []
    valid_zt = []
    for iz in active_zt:
        m = _feasible_cv_mask_for_zt(tbl, int(iz))
        idxs = np.where(m)[0]
        if len(idxs) > 0:
            valid_zt.append(int(iz))
            zt_L_idx.append(idxs)
            zt_L_arr.append(L_flat[idxs])
    valid_zt = np.array(valid_zt, dtype=np.int32)
    n_vzt = len(valid_zt)

    # Precompute eps_a, eps_b for each (K_eff, n_la)
    ea_s = np.exp(lea_s)  # (K_eff,)
    eb_s = np.exp(leb_s)  # (K_eff,)
    Ga_k = np.array([_gauss_bands(c["acid_bands"], la_lv, float(s)) for s in sh_s]) * ea_s[:, None]  # (K_eff, n_la)
    Gb_k = np.array([_gauss_bands(c["base_bands"], la_lv, float(s)) for s in sh_s]) * eb_s[:, None]  # (K_eff, n_la)

    # Precompute f_b, f_a for (K_eff, n_vzt)
    off_vzt = off_zt[valid_zt]
    ph_vzt = ph_flat[valid_zt]
    dT_vzt = dT_zt[valid_zt]
    win_vzt = win_zt[valid_zt]

    # pka_app: (K_eff, n_vzt)
    pka_app = pka_s[:, None] + dpka_s[:, None] * dT_vzt[None, :] + off_vzt[None, :]
    fb_kz = 1.0 / (1.0 + 10.0 ** (pka_app - ph_vzt[None, :]))  # (K_eff, n_vzt)
    fa_kz = 1.0 - fb_kz
    fafb_kz = fa_kz * fb_kz

    # Compute random baseline median per draw
    rp = land.sample_feasible(rng, 256)
    frand = np.empty(K_eff, dtype=np.float64)
    for k in range(K_eff):
        tk = np.array([
            pka_s[k] if nm == "pka0" else
            lea_s[k] if nm == "log_eps_acid" else
            leb_s[k] if nm == "log_eps_base" else
            sh_s[k] if nm == "band_shift_nm" else
            dpka_s[k]
            for nm in pnames
        ], dtype=float)
        frand[k] = float(np.median(land.response(rp, tk)))

    # For each (k, iz, il), compute a = fa*Ea + fb*Eb and coeff = win * LN10 * |Eb-Ea| * fa*fb / a
    # Wait: (K_eff, n_vzt, n_la) -> if K_eff=320, n_vzt=3000, n_la=8 -> 7.6M floats (~60MB), fast!
    # Even faster: first find upper bound f_ub = win * r * h_max, prune (iz, il) that are NEVER within 10% of max for any k!
    fstar = np.zeros(K_eff, dtype=np.float64)
    best_z_for_k = np.zeros((K_eff, 3), dtype=np.int32)  # (vzt_idx, il, cv_idx)

    # Compute a_kzl and r_kzl in chunks over la (only 8 wavelengths!)
    a_best_upper = np.zeros((K_eff, n_vzt, n_la), dtype=np.float32)
    r_w_kzl = np.zeros((K_eff, n_vzt, n_la), dtype=np.float32)
    for il in range(n_la):
        ea_l = Ga_k[:, il][:, None]  # (K_eff, 1)
        eb_l = Gb_k[:, il][:, None]
        a_kz = fa_kz * ea_l + fb_kz * eb_l  # (K_eff, n_vzt)
        r_kz = win_vzt[None, :] * LN10 * np.abs(eb_l - ea_l) * fafb_kz / np.maximum(a_kz, 1e-30)
        a_best_upper[:, :, il] = a_kz.astype(np.float32)
        r_w_kzl[:, :, il] = r_kz.astype(np.float32)

    # Upper bound on f(z, L; theta_k) is r_w_kzl * h_max.
    # For each k, compute true f*_k by checking only (vzt, il) with r_w_kzl * h_max >= 0.85 * max_z (r_w_kzl * h_max)!
    # Wait: what if the feasible L range at the top-r_w z doesn't include L*?
    # So let's check top 80 (vzt, il) pairs per k by r_w_kzl, PLUS any (vzt, il) where L* is inside [L_min, L_max]!
    L_min_vzt = np.array([arr[0] for arr in zt_L_arr], dtype=np.float32)
    L_max_vzt = np.array([arr[-1] for arr in zt_L_arr], dtype=np.float32)

    # Exact upper bound accounting for [L_min, L_max]:
    # Since h(u) is unimodal with peak at us, max_{L in [L_min, L_max]} h(L*a) = h(clip(us/a, L_min, L_max) * a)
    L_star_all = us / np.maximum(a_best_upper, 1e-30)
    L_clip = np.clip(L_star_all, L_min_vzt[None, :, None], L_max_vzt[None, :, None])
    u_clip = L_clip * a_best_upper
    f_ub_all = r_w_kzl * _h_pen(u_clip, a_lo, a_hi).astype(np.float32)  # (K_eff, n_vzt, n_la)

    # Now for each k, only (vzt, il) with f_ub_all[k] >= 0.96 * f_ub_max[k] can be the exact lattice optimum!
    f_ub_max = np.max(f_ub_all, axis=(1, 2))  # (K_eff,)
    for k in range(K_eff):
        cand_iz, cand_il = np.where(f_ub_all[k] >= 0.95 * f_ub_max[k])
        if len(cand_iz) == 0:
            flat_m = int(np.argmax(f_ub_all[k]))
            cand_iz, cand_il = np.array([flat_m // n_la]), np.array([flat_m % n_la])
        best_f = -1.0
        best_tup = (int(cand_iz[0]), int(cand_il[0]), int(zt_L_idx[int(cand_iz[0])][0]))
        for iz_i, il_i in zip(cand_iz.tolist(), cand_il.tolist()):
            a_val = float(a_best_upper[k, iz_i, il_i])
            rw_val = float(r_w_kzl[k, iz_i, il_i])
            arr = zt_L_arr[iz_i]
            pos = int(np.searchsorted(arr, us / max(a_val, 1e-30)))
            for p in (pos - 1, pos):
                if 0 <= p < len(arr):
                    u_val = float(arr[p]) * a_val
                    f_val = rw_val * float(_h_pen(np.array([u_val]), a_lo, a_hi)[0])
                    if f_val > best_f:
                        best_f = f_val
                        best_tup = (iz_i, il_i, int(zt_L_idx[iz_i][p]))
        fstar[k] = best_f
        best_z_for_k[k] = best_tup

    span = np.maximum(fstar - frand, 1e-12)
    thresh = fstar - tol * span  # (K_eff,) — required f(b; theta_k) >= thresh[k]

    # Recipe 4: Exact interval-stabbing compromise candidates + MILP weighted max coverage!
    # A (vzt, il) can cover draw k ONLY if f_ub_all[k, vzt, il] >= thresh[k]!
    can_cover = f_ub_all >= thresh[:, None, None]  # (K_eff, n_vzt, n_la)
    # Find promising (vzt, il) pairs that can cover at least 1% of posterior mass (or top 120 pairs by coverable weight)
    coverable_mass = np.tensordot(weights, can_cover.astype(np.float64), axes=(0, 0))  # (n_vzt, n_la)
    flat_cm = coverable_mass.ravel()
    top_n_z = min(150, int(np.sum(flat_cm > 0)))
    if top_n_z == 0:
        # Fallback: take best_z_for_k
        top_z_pairs = list({(int(r[0]), int(r[1])) for r in best_z_for_k})
    else:
        top_flat = np.argpartition(-flat_cm, top_n_z - 1)[:top_n_z]
        top_z_pairs = [(int(idx // n_la), int(idx % n_la)) for idx in top_flat]
        # Also include every unique (iz, il) from best_z_for_k
        seen = set(top_z_pairs)
        for r in best_z_for_k:
            tup = (int(r[0]), int(r[1]))
            if tup not in seen:
                seen.add(tup)
                top_z_pairs.append(tup)

    # For each promising (iz, il), find exact stabbing right-endpoints in zt_L_arr[iz]!
    cand_tuples: list[tuple[int, int, int]] = []  # (iz, il, cv_idx)
    cand_seen: set[tuple[int, int, int]] = set()
    # Always add draw optima
    for r in best_z_for_k:
        tup = (int(r[0]), int(r[1]), int(r[2]))
        if tup not in cand_seen:
            cand_seen.add(tup)
            cand_tuples.append(tup)
    for iz_i, il_i in top_z_pairs:
        ks = np.where(can_cover[:, iz_i, il_i])[0]
        if len(ks) == 0:
            continue
        rw = r_w_kzl[ks, iz_i, il_i].astype(np.float64)
        a_v = a_best_upper[ks, iz_i, il_i].astype(np.float64)
        h_req = thresh[ks] / np.maximum(rw, 1e-30)
        ok = h_req <= h_max
        if not np.any(ok):
            continue
        ks = ks[ok]
        a_v = a_v[ok]
        h_req = h_req[ok]
        u_hi = np.interp(h_req, h_right_rev, u_right_rev)
        L_hi = u_hi / np.maximum(a_v, 1e-30)
        arr = zt_L_arr[iz_i]
        idxs_arr = zt_L_idx[iz_i]
        pos = np.searchsorted(arr, L_hi, side="right") - 1
        pos = np.clip(pos, 0, len(arr) - 1)
        for p in np.unique(pos):
            tup = (iz_i, il_i, int(idxs_arr[int(p)]))
            if tup not in cand_seen:
                cand_seen.add(tup)
                cand_tuples.append(tup)

    M_cand = len(cand_tuples)
    iz_c = np.array([t[0] for t in cand_tuples], dtype=np.int32)
    il_c = np.array([t[1] for t in cand_tuples], dtype=np.int32)
    cv_c = np.array([t[2] for t in cand_tuples], dtype=np.int32)
    L_c = L_flat[cv_c]

    a_kc = a_best_upper[:, iz_c, il_c].astype(np.float64)
    rw_kc = r_w_kzl[:, iz_c, il_c].astype(np.float64)
    F_kc = rw_kc * _h_pen(a_kc * L_c[None, :], a_lo, a_hi)
    fstar = np.maximum(fstar, np.max(F_kc, axis=1))
    span = np.maximum(fstar - frand, 1e-12)
    H = (fstar[:, None] - F_kc) / span[:, None] <= tol

    col_mass = weights @ H.astype(np.float64)
    exp_F = weights @ F_kc
    keep_cols = np.where(col_mass > 0)[0]
    if len(keep_cols) == 0:
        keep_cols = np.argsort(-exp_F)[:min(50, M_cand)]
    order_col = keep_cols[np.argsort(-col_mass[keep_cols])]
    sig_seen = set()
    uniq_cols = []
    for j in order_col:
        sig = H[:, j].tobytes()
        if sig not in sig_seen:
            sig_seen.add(sig)
            uniq_cols.append(int(j))
            if len(uniq_cols) >= 1200:
                break
    H_u = H[:, uniq_cols]
    U = len(uniq_cols)
    bs = int(inp["budget"]["batch_size"])

    chosen_g: list[int] = []
    covered = np.zeros(K_eff, dtype=bool)
    for _ in range(bs):
        gain = (weights[:, None] * (H_u & ~covered[:, None])).sum(0)
        if chosen_g:
            gain[chosen_g] = -1.0
        if gain.max() <= 0:
            break
        j = int(np.argmax(gain))
        chosen_g.append(j)
        covered |= H_u[:, j]
    best_cov = float(weights[covered].sum())
    best_sel = list(chosen_g)

    if best_cov < 0.999999 and U > bs and bs > 0:
        c_obj = np.concatenate([np.zeros(U), -weights])
        integrality = np.concatenate([np.ones(U, dtype=int), np.zeros(K_eff, dtype=int)])
        lb = np.zeros(U + K_eff)
        ub = np.ones(U + K_eff)

        rows_i, cols_j, vals = [], [], []
        rows_i.extend([0] * U)
        cols_j.extend(range(U))
        vals.extend([1.0] * U)
        nz_k, nz_j = np.where(H_u)
        rows_i.extend((nz_k + 1).tolist())
        cols_j.extend(nz_j.tolist())
        vals.extend([-1.0] * len(nz_k))
        rows_i.extend(range(1, K_eff + 1))
        cols_j.extend(range(U, U + K_eff))
        vals.extend([1.0] * K_eff)

        A_mat = csc_matrix((vals, (rows_i, cols_j)), shape=(1 + K_eff, U + K_eff))
        ub_con = np.zeros(1 + K_eff)
        ub_con[0] = float(bs)
        lb_con = np.full(1 + K_eff, -np.inf)

        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_mat, lb_con, ub_con),
            options={"time_limit": 1.0, "mip_rel_gap": 1e-4},
        )
        if res.x is not None:
            milp_sel = [j for j in range(U) if res.x[j] > 0.5][:bs]
            if milp_sel:
                cov_m = np.any(H_u[:, milp_sel], axis=1)
                val_m = float(weights[cov_m].sum())
                if val_m > best_cov + 1e-9:
                    best_cov = val_m
                    best_sel = milp_sel

    chosen_orig = [uniq_cols[j] for j in best_sel]
    if len(chosen_orig) < bs:
        H_tight = (fstar[:, None] - F_kc) / span[:, None] <= 0.025
        cov_t = np.any(H_tight[:, chosen_orig], axis=1) if chosen_orig else np.zeros(K_eff, dtype=bool)
        while len(chosen_orig) < bs:
            gain_t = (weights[:, None] * (H_tight & ~cov_t[:, None])).sum(0)
            gain_t[chosen_orig] = -1.0
            if gain_t.max() > 0:
                j_add = int(np.argmax(gain_t))
                cov_t |= H_tight[:, j_add]
            else:
                j_add = chosen_orig[0] if chosen_orig else int(np.argmax(exp_F))
            chosen_orig.append(j_add)

    batch_vecs = []
    for orig_j in chosen_orig[:bs]:
        iz_i, il_i, cv_i = cand_tuples[orig_j]
        vzt = int(valid_zt[iz_i])
        vec = _make_vec(
            land,
            float(ph_flat[vzt]),
            float(tbl["na_flat"][vzt]),
            float(la_lv[il_i]),
            float(t_flat[vzt]),
            float(c_flat[cv_i]),
            float(v_flat[cv_i]),
        )
        batch_vecs.append(vec)
    batch_arr = np.array(batch_vecs, dtype=float)
    assert np.all(land.compilable_mask(batch_arr)), "Infeasible point proposed!"

    exp_batch = np.array([float(exp_F[j]) for j in chosen_orig[:bs]])
    best_b = int(np.argmax(exp_batch))
    x_pred = batch_arr[best_b]
    f_pred = float(land.response(x_pred[None], th_map)[0])

    return {
        "analysis": {
            "est_params": {k: round(float(v), 5) for k, v in zip(land.param_names, th_map)},
            "predicted_optimum": land.vec_to_x(x_pred),
            "predicted_value": round(f_pred, 5),
        },
        "next_batch": [land.vec_to_x(x) for x in batch_arr],
        "rationale": "Exact quadrature + MILP weighted coverage over feasible lattice.",
    }


def solve_design(item: Mapping[str, Any]) -> dict[str, Any]:
    if item["input"]["model"]["kind"] == "indicator_assay":
        return solve_indicator_assay(item)
    return _solve_design_posterior_cover(item)


# ------------------------------------------------------------ previous solver, kept for electrolyte items


DEFAULT_K = 160
DEFAULT_TOL = 0.04
DEFAULT_PROPOSALS = 96


def _solve_design_posterior_cover(
    item: Mapping[str, Any],
    *,
    K: int = DEFAULT_K,
    tol: float = DEFAULT_TOL,
    M: int = DEFAULT_PROPOSALS,
    starts: int = 12,
) -> dict[str, Any]:
    """Return a design answer dict for ``item`` using only public information."""
    pub = public_item(item)
    inp = pub["input"]
    land = make_landscape(inp["model"])
    rng = np.random.default_rng([int(pub.get("seed", 0)) % (2**63), 7])
    X, y = observations(land, pub)
    sigma = estimate_noise(X, y)
    th, cov, _ = fit_parameters(land, X, y, rng, n_starts=starts, max_nfev=300)
    mu0, s0 = land.prior_mean, land.prior_std
    lo, hi = mu0 - 4 * s0, mu0 + 4 * s0

    def logpost(T: np.ndarray) -> np.ndarray:
        out = np.empty(len(T))
        for i, t in enumerate(T):
            r = (land.response(X, t) - y) / sigma
            out[i] = -0.5 * np.sum(r * r) - 0.5 * np.sum(((t - mu0) / s0) ** 2)
        return out

    covi = 2.0 * (0.5 * (cov + cov.T)) + 1e-12 * np.eye(len(th))
    n1 = int(0.7 * M * 20)
    n2 = M * 20 - n1
    A = rng.multivariate_normal(th, covi, size=n1, method="eigh")
    B = mu0 + s0 * rng.standard_normal((n2, len(th)))
    T = np.clip(np.vstack([A, B]), lo, hi)
    from scipy.stats import multivariate_normal as mvn

    try:
        qa = mvn(th, covi, allow_singular=True).logpdf(T)
    except Exception:
        qa = np.full(len(T), -np.inf)
    qb = np.sum(-0.5 * ((T - mu0) / s0) ** 2 - np.log(s0 * np.sqrt(2 * np.pi)), axis=1)
    logq = np.logaddexp(np.log(0.7) + qa, np.log(0.3) + qb)
    lw = logpost(T) - logq
    lw -= lw.max()
    w = np.exp(lw)
    w /= w.sum()
    idx = rng.choice(len(T), size=K, p=w)
    Ts = np.vstack([th[None], T[idx]])
    pool = np.vstack([land.sample_feasible(rng, 800), X[land.compilable_mask(X)]])
    rp = land.sample_feasible(rng, 256)
    cands, fstar, frand = [], [], []
    for t in Ts:

        def fn(Z, t=t):
            return land.response(Z, t)

        x, f = land.maximize(fn, rng, pool=pool, n_starts=4, max_sweeps=8, pair_radius=2)
        cands.append(x)
        fstar.append(f)
        frand.append(np.median(fn(rp)))
    C = np.unique(np.array(cands), axis=0)
    F = np.array([land.response(C, t) for t in Ts])
    fstar = np.maximum(np.array(fstar), F.max(1))
    span = np.maximum(fstar - np.array(frand), 1e-12)
    hit = (fstar[:, None] - F) / span[:, None] <= tol
    bs = int(inp["budget"]["batch_size"])
    chosen: list[int] = []
    covered = np.zeros(len(Ts), bool)
    for _ in range(bs):
        gain = (hit & ~covered[:, None]).sum(0)
        if chosen:
            gain[chosen] = -1
        if gain.max() <= 0:
            break
        j = int(np.argmax(gain))
        chosen.append(j)
        covered |= hit[:, j]
    batch = [C[j] for j in chosen]
    k0 = int(np.argmax(hit.sum(0)))
    while len(batch) < bs:
        batch.append(C[k0])
    est = {k: float(v) for k, v in zip(land.param_names, th)}
    return {
        "analysis": {
            "est_params": est,
            "predicted_optimum": land.vec_to_x(C[k0]),
            "predicted_value": float(np.mean(F[:, k0])),
        },
        "next_batch": [land.vec_to_x(b) for b in batch],
        "rationale": "SIR posterior + max-coverage batch.",
    }

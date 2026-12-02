"""Tests for frontier Pseudo-Voigt L1-NNLS deconvolution, MS/MS spectral entropy, and CIF/DIF/ROD parsers."""

from __future__ import annotations

import math
import random

import pytest


from autolab.decision.attrib.blame import AttributionOutcome, diagnose_assay

from autolab.decision.attrib.deconvolution import build_pseudo_voigt_spectrum, caglioti_fwhm, convolve_pseudo_voigt_broadening, deconvolve_frontier_spectrum, deconvolve_multiphase_library, elastic_nnls, pseudo_voigt_profile

from autolab.decision.attrib.xrd_deconvolve import build_gaussian_spectrum, deconvolve_spectrum


def test_elastic_nnls_numpy_stdlib_parity_kkt_and_l1_sparsity() -> None:
    pytest.importorskip("numpy")
    grid = [15.0 + 0.15 * i for i in range(240)]
    cols = [
        build_pseudo_voigt_spectrum(grid, [(22.0, 1.0, 0.45, 0.5), (38.0, 0.6, 0.45, 0.5)]),
        build_pseudo_voigt_spectrum(grid, [(29.4, 1.0, 0.45, 0.5), (43.2, 0.4, 0.45, 0.5)]),
        build_pseudo_voigt_spectrum(grid, [(26.6, 1.0, 0.45, 0.5), (50.1, 0.3, 0.45, 0.5)]),
        build_pseudo_voigt_spectrum(grid, [(33.1, 1.0, 0.45, 0.5)]),
        build_pseudo_voigt_spectrum(grid, [(47.5, 1.0, 0.45, 0.5)]),
    ]
    rng = random.Random(2026)
    obs = [
        max(0.0, 0.85 * cols[1][i] + 0.45 * cols[2][i] + rng.gauss(0.0, 0.015))
        for i in range(len(grid))
    ]
    weights = [1.0 + 0.5 * (i % 3) for i in range(len(grid))]

    res_np = elastic_nnls(
        cols,
        obs,
        l1_alpha=0.18,
        l2_alpha=1e-3,
        sample_weights=weights,
        use_numpy=True,
    )
    res_py = elastic_nnls(
        cols,
        obs,
        l1_alpha=0.18,
        l2_alpha=1e-3,
        sample_weights=weights,
        use_numpy=False,
    )
    assert res_np.converged and res_py.converged
    assert res_np.kkt_max_violation <= 1e-10
    assert res_py.kkt_max_violation <= 1e-10
    assert res_np.objective == pytest.approx(res_py.objective, abs=1e-9)
    for w_np, w_py in zip(res_np.weights, res_py.weights):
        assert w_np == pytest.approx(w_py, abs=1e-8)

    # Absent distractor phases (0, 3, 4) are driven strictly to 0.0 by L1 sparsity
    assert res_py.weights[0] == 0.0
    assert res_py.weights[3] == 0.0
    assert res_py.weights[4] == 0.0
    assert set(res_py.support_indices) == {1, 2}

    # Support debiasing eliminates L1 shrinkage bias on active phases 1 and 2
    res_debiased = elastic_nnls(
        cols,
        obs,
        l1_alpha=0.18,
        l2_alpha=1e-6,
        sample_weights=weights,
        debias_support=True,
        use_numpy=False,
    )
    assert res_debiased.weights[1] == pytest.approx(0.85, abs=0.025)
    assert res_debiased.weights[2] == pytest.approx(0.45, abs=0.025)
    assert res_debiased.weights[0] == 0.0


def test_shift_voigt_l1_nnls_beats_naive_and_rigid_nnls_under_shift_and_broadening() -> None:
    grid = [15.0 + 0.08 * i for i in range(625)]  # 15..65 deg
    # Sharp reference library (Gaussian FWHM = 0.22 deg) of 8 candidate minerals
    library_specs = [
        ("Calcite", [(23.05, 0.12), (29.40, 1.00), (35.97, 0.14), (39.41, 0.18), (43.16, 0.18)]),
        ("Aragonite", [(26.21, 1.00), (27.22, 0.55), (33.13, 0.46), (37.88, 0.38), (45.85, 0.52)]),
        ("Quartz", [(20.86, 0.22), (26.64, 1.00), (36.54, 0.08), (50.14, 0.14)]),
        ("Anatase", [(25.28, 1.00), (37.80, 0.20), (48.05, 0.35), (53.89, 0.20)]),
        ("Rutile", [(27.45, 1.00), (36.09, 0.48), (41.23, 0.22), (54.32, 0.58)]),
        ("Halite", [(31.69, 1.00), (45.45, 0.55), (56.48, 0.18)]),
        ("Witherite", [(23.90, 1.00), (24.30, 0.48), (34.09, 0.24), (41.98, 0.26)]),
        ("Fluorite", [(28.27, 1.00), (47.01, 0.55), (55.77, 0.30)]),
    ]
    sigma_sharp = 0.22 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    library = [
        (
            name,
            build_gaussian_spectrum(grid, [(ang, h, sigma_sharp) for ang, h in pks]),
        )
        for name, pks in library_specs
    ]

    # Experimental mixture of ONLY Calcite + Quartz with:
    #   +0.26 deg specimen-displacement zero-point shift,
    #   Pseudo-Voigt size-broadened FWHM = 0.52 deg (eta = 0.60 Lorentzian wings),
    #   smooth amorphous glass background halo + realistic detector noise!
    rng = random.Random(77)
    true_shift = 0.26
    cal_exp = build_pseudo_voigt_spectrum(
        grid,
        [(ang + true_shift, h, 0.52, 0.60) for ang, h in library_specs[0][1]],
    )
    qtz_exp = build_pseudo_voigt_spectrum(
        grid,
        [(ang + true_shift, h, 0.52, 0.60) for ang, h in library_specs[2][1]],
    )
    n = len(grid)
    observed = [
        max(
            0.0,
            0.85 * cal_exp[i]
            + 0.60 * qtz_exp[i]
            + 0.06 * math.sin(math.pi * i / float(n - 1))
            + rng.gauss(0.0, 0.012),
        )
        for i in range(n)
    ]

    naive_res = deconvolve_multiphase_library(observed, grid, library, method="naive_peak_cosine")
    rigid_res = deconvolve_multiphase_library(observed, grid, library, method="rigid_gaussian_nnls")
    frontier_res = deconvolve_multiphase_library(
        observed,
        grid,
        library,
        method="shift_voigt_l1_nnls",
        max_zero_shift=0.35,
    )

    true_set = {"Calcite", "Quartz"}
    assert set(frontier_res.detected_phases) == true_set
    assert set(naive_res.detected_phases) != true_set
    assert naive_res.rwp_permille > frontier_res.rwp_permille
    assert frontier_res.rwp_permille < rigid_res.rwp_permille
    assert frontier_res.rwp_permille <= 100
    assert rigid_res.rwp_permille > 350
    assert frontier_res.fitted_zero_shift == pytest.approx(true_shift, abs=0.04)

    # Also verify deconvolve_spectrum(shift_search_mode="golden_section") + Caglioti helpers
    assert caglioti_fwhm(40.0) > 0.20
    pv_single = pseudo_voigt_profile(grid, grid[188], 1.0, 0.4, eta=0.5)
    assert max(pv_single) == pytest.approx(1.0, abs=1e-9)
    conv = convolve_pseudo_voigt_broadening(library[0][1], grid, fwhm_add=0.30, eta=0.5)
    assert len(conv) == len(grid)

    gs_deconv = deconvolve_spectrum(
        observed,
        [library[2][1]],  # Quartz as precursor
        library[0][1],    # Calcite as target
        two_theta_grid=grid,
        max_peak_shift_deg=0.35,
        background_poly_degree=3,
        shift_search_mode="golden_section",
    )
    assert gs_deconv.target_signal_present is True
    assert gs_deconv.spectral_residual_permille <= 100
    assert diagnose_assay(gs_deconv.to_assay_telemetry()).outcome is AttributionOutcome.CERTIFIED_POSITIVE

    # And ensure deconvolve_frontier_spectrum catches shifted ghost precursor
    ghost_prec = build_pseudo_voigt_spectrum(
        grid, [(29.40 + 0.22, 1.0, 0.48, 0.55), (39.41 + 0.22, 0.18, 0.48, 0.55)]
    )
    ghost_res = deconvolve_frontier_spectrum(
        ghost_prec,
        [library[0][1]],
        library[0][1],
        two_theta_grid=grid,
        max_peak_shift_deg=0.35,
    )
    assert ghost_res.precursor_overlap_permille >= 400





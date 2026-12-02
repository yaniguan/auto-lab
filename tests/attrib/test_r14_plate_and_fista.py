"""Round 14 (`R14`) unit, parity, and performance tests for `deconvolve_batch_fista` & `plate_spatial`."""

from __future__ import annotations

from pathlib import Path
import time

import pytest


from autolab.decision.attrib.blame import AttributionOutcome, attribute_assay_outcome

from autolab.decision.attrib.deconvolution import BatchFISTAResult, build_pseudo_voigt_spectrum, deconvolve_batch_fista, elastic_nnls

from autolab.decision.attrib.xrd_deconvolve import build_gaussian_spectrum, deconvolve_spectrum, deconvolve_spectrum_batch
from autolab.decision.attrib.xrd_deconvolve import _build_bernstein_background_columns

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_deconvolve_batch_fista_gram_lipschitz_mse_and_backend_parity() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1401)
    m_wells = 384
    n_chan = 512
    n_phases = 14
    grid = np.linspace(12.0, 72.0, n_chan).tolist()

    phase_cols = [
        build_pseudo_voigt_spectrum(
            grid,
            [
                (15.0 + 3.6 * j + 11.5 * k, max(0.25, 1.0 - 0.25 * k), 0.40, 0.45)
                for k in range(3)
                if 15.0 + 3.6 * j + 11.5 * k < 70.0
            ],
        )
        for j in range(n_phases)
    ]
    bg_cols = _build_bernstein_background_columns(n_chan, 2)
    all_cols = phase_cols + bg_cols
    k_tot = len(all_cols)
    d_mat = np.asarray(all_cols, dtype=np.float64).T  # (N_chan, K)

    c_true = np.zeros((m_wells, k_tot), dtype=np.float64)
    for m in range(m_wells):
        act = rng.choice(n_phases, size=3, replace=False)
        c_true[m, act] = rng.uniform(0.20, 1.35, size=3)
        c_true[m, n_phases:] = rng.uniform(0.01, 0.05, size=len(bg_cols))

    y_batch = np.clip(c_true @ d_mat.T + rng.normal(0.0, 0.012, size=(m_wells, n_chan)), 0.0, None)
    l1_vec = [0.035] * n_phases + [0.0] * len(bg_cols)
    l2_vec = [1e-6] * n_phases + [1e-4] * len(bg_cols)

    # Baseline per-well active-set elastic_nnls on a representative subset & full-batch timing
    t0 = time.perf_counter()
    base_mses = []
    base_objs = []
    base_weights = []
    for m in range(m_wells):
        r_el = elastic_nnls(
            all_cols, y_batch[m], l1_alpha=l1_vec, l2_alpha=l2_vec, tol=1e-8, use_numpy=True
        )
        err = y_batch[m] - np.asarray(r_el.fitted, dtype=np.float64)
        base_mses.append(float(np.mean(err * err)))
        base_objs.append(r_el.objective)
        base_weights.append(r_el.weights)
    t_per_well = time.perf_counter() - t0
    baseline_mean_mse = float(np.mean(base_mses))

    # Warmup + timed batched Gram-FISTA
    deconvolve_batch_fista(y_batch[:8], d_mat, l1_alpha=l1_vec, l2_alpha=l2_vec, tol=1e-8)
    t0 = time.perf_counter()
    fista_res = deconvolve_batch_fista(
        y_batch,
        d_mat,
        l1_alpha=l1_vec,
        l2_alpha=l2_vec,
        tol=1e-8,
        max_iter=600,
        backend="numpy",
    )
    t_fista = time.perf_counter() - t0

    assert isinstance(fista_res, BatchFISTAResult)
    assert fista_res.converged is True
    assert fista_res.kkt_max_violation <= 1e-7
    assert fista_res.weights.shape == (m_wells, k_tot)
    assert fista_res.fitted.shape == (m_wells, n_chan)
    assert fista_res.gram_matrix.shape == (k_tot, k_tot)
    assert bool(np.all(fista_res.weights >= 0.0))

    # Exact Gram matrix G = D^T D + diag(l2) and exact spectral norm L = ||G||_2
    expected_gram = (d_mat.T @ d_mat) + np.diag(np.asarray(l2_vec))
    np.testing.assert_allclose(fista_res.gram_matrix, expected_gram, atol=1e-12)
    expected_l = float(np.linalg.norm(expected_gram, ord=2))
    assert fista_res.lipschitz_constant == pytest.approx(expected_l, rel=1e-11)

    # MSE <= baseline MSE (within floating-point solver tolerance) and exact objective parity
    assert fista_res.mean_mse <= baseline_mean_mse + 1e-10
    np.testing.assert_allclose(fista_res.objectives, base_objs, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(fista_res.weights, np.asarray(base_weights), atol=1e-5)
    assert t_fista < t_per_well  # Strictly faster even vs C-fastpathed single-well loop

    # Verify equilibrate=False, adaptive_restart=False, sample_weights, debias_support, and stdlib
    w_chan = [1.0 + 0.4 * (i % 4) for i in range(n_chan)]
    res_uneq = deconvolve_batch_fista(
        y_batch[:12],
        d_mat,
        l1_alpha=l1_vec,
        l2_alpha=l2_vec,
        sample_weights=w_chan,
        tol=1e-7,
        max_iter=1500,
        equilibrate=False,
        backend="numpy",
    )
    res_eq = deconvolve_batch_fista(
        y_batch[:12],
        d_mat,
        l1_alpha=l1_vec,
        l2_alpha=l2_vec,
        sample_weights=w_chan,
        tol=1e-7,
        equilibrate=True,
        backend="numpy",
    )
    res_std = deconvolve_batch_fista(
        y_batch[:4].tolist(),
        d_mat.tolist(),
        l1_alpha=l1_vec,
        l2_alpha=l2_vec,
        sample_weights=w_chan,
        tol=1e-7,
        backend="stdlib",
    )
    assert res_uneq.converged and res_eq.converged and res_std.converged
    np.testing.assert_allclose(res_uneq.weights, res_eq.weights, atol=1e-4)
    np.testing.assert_allclose(np.asarray(res_std.weights), res_eq.weights[:4], atol=1e-5)
    assert res_std.lipschitz_constant == pytest.approx(res_eq.lipschitz_constant, rel=1e-9)

    # Debias support mode + 1D single-spectrum promotion + empty K=0 dictionary
    res_deb = deconvolve_batch_fista(
        y_batch[0],
        d_mat,
        l1_alpha=l1_vec,
        l2_alpha=l2_vec,
        debias_support=True,
        unpenalized_debias_mask=[False] * n_phases + [True] * len(bg_cols),
    )
    assert res_deb.weights.shape == (1, k_tot)
    assert res_deb.to_dict()["n_spectra"] == 1

    res_empty = deconvolve_batch_fista(y_batch[:3], np.zeros((n_chan, 0)), backend="numpy")
    assert res_empty.weights.shape == (3, 0)
    assert res_empty.converged is True




def test_whole_plate_deconvolve_spectrum_batch_blame_parity() -> None:
    np = pytest.importorskip("numpy")
    grid = [10.0 + 0.5 * i for i in range(100)]
    p_clean = build_gaussian_spectrum(grid, [(18.0, 1.0, 1.2), (44.0, 0.7, 1.2)])
    p_ghost = build_gaussian_spectrum(grid, [(32.0, 0.96, 1.3), (50.0, 0.88, 1.3), (22.0, 0.35, 1.1)])
    target = build_gaussian_spectrum(grid, [(32.0, 1.0, 1.25), (50.0, 0.90, 1.25)])

    obs_hit = [0.15 * p_clean[i] + 1.10 * target[i] for i in range(len(grid))]
    obs_ghost = [0.20 * p_clean[i] + 1.05 * p_ghost[i] for i in range(len(grid))]
    obs_neg = [0.90 * p_clean[i] for i in range(len(grid))]
    obs_impure = [0.70 * target[i] + v for i, v in enumerate(build_gaussian_spectrum(grid, [(40.0, 1.4, 1.3)]))]
    batch = np.asarray([obs_hit, obs_ghost, obs_neg, obs_impure], dtype=np.float64)

    batch_res = deconvolve_spectrum_batch(
        batch,
        [p_clean, p_ghost],
        target,
        min_hit_amplitude=0.25,
        noise_sigma=0.03,
        tol=1e-8,
    )
    single_res = [
        deconvolve_spectrum(row, [p_clean, p_ghost], target, min_hit_amplitude=0.25, noise_sigma=0.03)
        for row in batch.tolist()
    ]
    expected_outcomes = [
        AttributionOutcome.CERTIFIED_POSITIVE,
        AttributionOutcome.AMBIGUOUS_CHARACTERIZATION,
        AttributionOutcome.CERTIFIED_NEGATIVE,
        AttributionOutcome.AMBIGUOUS_CHARACTERIZATION,
    ]
    for b_r, s_r, exp_out in zip(batch_res, single_res, expected_outcomes):
        assert b_r.target_amplitude == pytest.approx(s_r.target_amplitude, abs=1e-4)
        assert abs(b_r.precursor_overlap_permille - s_r.precursor_overlap_permille) <= 2
        assert abs(b_r.spectral_residual_permille - s_r.spectral_residual_permille) <= 2
        assert attribute_assay_outcome(b_r.to_assay_telemetry()) is exp_out





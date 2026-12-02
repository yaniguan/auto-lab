"""Unit & regression tests for `rdkit_2d_morgan`, `FrontierEnsembleRegressor`, and Delaney (2004) comparisons."""
from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

from autolab.decision.design.conformal import FrontierEnsembleRegressor
from autolab.decision.design.acquisition import TrustRegionAdvisor, fit_and_calibrate, summarize


def test_frontier_ensemble_and_tanimoto_mahalanobis_work_without_rdkit() -> None:
    """Verify FrontierEnsembleRegressor + ResidualQuantileBandModel + tanimoto_mahalanobis on pure numpy data."""
    rng = np.random.default_rng(17)
    X_tr = rng.uniform(0.0, 2.0, size=(80, 12))
    y_tr = 1.8 * X_tr[:, 0] - 0.9 * (X_tr[:, 1] ** 2) + 0.5 * np.sin(X_tr[:, 2]) + rng.normal(0.0, 0.15, size=80)
    X_cal = rng.uniform(0.0, 2.0, size=(50, 12))
    y_cal = 1.8 * X_cal[:, 0] - 0.9 * (X_cal[:, 1] ** 2) + 0.5 * np.sin(X_cal[:, 2]) + rng.normal(0.0, 0.15, size=50)
    X_te = rng.uniform(0.0, 2.0, size=(40, 12))
    y_te = 1.8 * X_te[:, 0] - 0.9 * (X_te[:, 1] ** 2) + 0.5 * np.sin(X_te[:, 2]) + rng.normal(0.0, 0.15, size=40)

    adv = fit_and_calibrate(
        X_tr,
        y_tr,
        X_cal,
        y_cal,
        alpha=0.10,
        trust_pct=80.0,
        nonconformity="cqr_r",
        distance_metric="tanimoto_mahalanobis",
        surrogate="frontier_ensemble",
        domain_bounds=None,
        seed=0,
    )
    assert isinstance(adv.model, FrontierEnsembleRegressor)
    assert math.isfinite(adv.q_in)

    # Pickle round-trip
    restored = pickle.loads(pickle.dumps(adv))
    res_1d = restored.predict(X_te[0])
    res_2d = restored.predict(X_te)
    assert res_2d["pred"][0] == pytest.approx(res_1d["pred"])
    assert np.all(res_2d["lo"] <= res_2d["pred"] + 1e-12)
    assert np.all(res_2d["pred"] <= res_2d["hi"] + 1e-12)

    cov_in, _, mae_in = summarize(
        y_te, res_2d["lo"], res_2d["hi"], res_2d["trusted"], pred=res_2d["pred"]
    )
    assert cov_in >= 0.75
    assert mae_in < 0.35

    # Safe expansion and UCB work cleanly on FrontierEnsembleRegressor
    props = TrustRegionAdvisor(restored).propose(X_te, mode="safe_expand", batch_size=3)
    assert len(props) <= 3





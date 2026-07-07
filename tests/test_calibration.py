import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from tessera import (
    bh_fdr,
    camera_vif,
    fisher_z,
    inv_fisher_z,
    overlap_corr_of_corrs,
    rotation_null_ces,
    spearman,
    studentized_permutation_pvalue,
    zou2007_difference_ci,
)
from tessera.calibration import vif_adjusted_pvalue


def test_fisher_z_roundtrip():
    for r in [-0.9, -0.3, 0.0, 0.42, 0.95]:
        assert inv_fisher_z(fisher_z(r)) == pytest.approx(r, abs=1e-9)


def test_overlap_corr_of_corrs_identical_columns():
    # if the two correlations share an identical second variable (r_kh = 1), c -> 1
    assert overlap_corr_of_corrs(0.4, 0.4, 1.0) == pytest.approx(1.0, abs=1e-9)


def test_zou2007_ci_brackets_estimate_and_excludes_zero_for_strong_signal():
    prop = np.tile(np.arange(1, 11), 5).astype(float)
    rng = np.random.default_rng(0)
    fwd = prop + rng.normal(0, 1.0, prop.size)  # strong positive
    rev = rng.normal(0, 1.0, prop.size)  # flat
    r_jk = spearman(prop, fwd)
    r_jh = spearman(prop, rev)
    r_kh = spearman(fwd, rev)
    ci = zou2007_difference_ci(r_jk, r_jh, r_kh, n=prop.size)
    assert ci.estimate == pytest.approx(r_jk - r_jh)
    assert ci.low <= ci.estimate <= ci.high
    assert ci.low > 0.0


def test_zou2007_requires_n_above_3():
    with pytest.raises(ValueError):
        zou2007_difference_ci(0.5, 0.1, 0.0, n=3)


def test_camera_vif_formula():
    assert camera_vif(0.1, 11) == pytest.approx(2.0)
    assert camera_vif(0.0, 50) == pytest.approx(1.0)  # no inflation when uncorrelated
    assert camera_vif(0.5, 1) == pytest.approx(1.0)  # singleton set


def test_vif_adjusted_pvalue_inflates_with_correlation():
    p_indep = vif_adjusted_pvalue(0.4, n=50, vif=1.0)
    p_corr = vif_adjusted_pvalue(0.4, n=50, vif=5.0)
    assert 0.0 <= p_indep <= 1.0
    assert p_corr > p_indep  # inflated variance -> larger (more conservative) p


def test_bh_fdr_matches_statsmodels():
    p = np.array([0.001, 0.01, 0.02, 0.5, 0.9])
    expected = multipletests(p, method="fdr_bh")[1]
    np.testing.assert_allclose(bh_fdr(p), expected)


def test_bh_fdr_nan_passthrough():
    q = bh_fdr(np.array([0.01, np.nan, 0.2]))
    assert np.isnan(q[1])
    assert np.isfinite(q[0]) and np.isfinite(q[2])
    assert ((q[[0, 2]] >= 0) & (q[[0, 2]] <= 1)).all()


def test_studentized_permutation_signal_vs_noise():
    rng = np.random.default_rng(0)
    x = np.arange(14, dtype=float)
    y_signal = x + rng.normal(0, 0.5, x.size)
    y_noise = rng.normal(0, 1.0, x.size)
    p_signal = studentized_permutation_pvalue(x, y_signal, n_perm=999, seed=0)
    p_noise = studentized_permutation_pvalue(x, y_noise, n_perm=999, seed=0)
    assert p_signal < 0.05
    assert p_noise > p_signal


def test_rotation_null_ces_centered_near_zero():
    prop = np.tile(np.arange(1, 11), 6).astype(float)
    rng = np.random.default_rng(0)
    fwd = prop + rng.normal(0, 1.0, prop.size)
    rev = rng.normal(0, 1.0, prop.size)
    null = rotation_null_ces(prop, fwd, rev, n_rot=120, seed=0)
    assert null.size == 120
    assert abs(np.mean(null)) < 0.3
    assert np.std(null) > 0.01

import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from camelyon_mil import stats


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(50):
        y = rng.integers(0, 2, 60)
        if y.min() == y.max():
            y[0] = 1 - y[0]
        s = np.round(rng.random(60) + 0.3 * y, 1)
        assert stats.auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_auc_nan_with_one_class():
    assert math.isnan(stats.auc(np.zeros(5, int), np.arange(5.0)))
    assert math.isnan(stats.auc(np.ones(5, int), np.arange(5.0)))


def _delong_reference(y, s):
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)

    def psi(a, b):
        return 1.0 if a > b else 0.5 if a == b else 0.0

    v10 = np.array([np.mean([psi(p, q) for q in neg]) for p in pos])
    v01 = np.array([np.mean([psi(p, q) for p in pos]) for q in neg])
    theta = v10.mean()
    var = np.var(v10, ddof=1) / m + np.var(v01, ddof=1) / n
    return theta, var


def test_delong_matches_reference_variance():
    rng = np.random.default_rng(1)
    for _ in range(5):
        y = np.r_[np.ones(25, int), np.zeros(40, int)]
        s = np.round(rng.normal(size=65) + 0.8 * y, 1)
        theta, var = _delong_reference(y, s)
        a, lo, hi = stats.delong(y, s)
        assert a == pytest.approx(stats.auc(y, s), abs=1e-12)
        assert a == pytest.approx(theta, abs=1e-12)
        half = 1.959963984540054 * math.sqrt(var)
        assert lo == pytest.approx(max(0.0, theta - half), abs=1e-12)
        assert hi == pytest.approx(min(1.0, theta + half), abs=1e-12)
        # variance itself, recovered from the unclipped interval width
        assert stats._delong_variance(y, s) == pytest.approx(var, abs=1e-12)


def test_delong_known_perfect_case():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.7, 0.9])
    assert stats.delong(y, s) == (1.0, 1.0, 1.0)


def test_stratified_indices():
    y = np.array([0] * 7 + [1] * 3)
    idx = stats.stratified_indices(y, 20, seed=3)
    assert idx.shape == (20, 10)
    for row in idx:
        assert (y[row] == 1).sum() == 3 and (y[row] == 0).sum() == 7
    assert np.array_equal(idx, stats.stratified_indices(y, 20, seed=3))
    assert not np.array_equal(idx, stats.stratified_indices(y, 20, seed=4))


def _fixture_groups():
    # 3 hospitals x 4 patients x 5 slides
    groups, strata = [], []
    for h in range(3):
        for p in range(4):
            groups += [f"h{h}p{p}"] * 5
            strata += [f"h{h}"] * 5
    return np.array(groups), np.array(strata)


def test_cluster_indices_whole_groups_and_counts():
    groups, strata = _fixture_groups()
    sets = stats.cluster_indices(groups, strata, 10, seed=5)
    assert len(sets) == 10
    for idx in sets:
        assert len(idx) == 60  # 12 groups x 5 slides
        for h in range(3):
            in_h = [i for i in idx if strata[i] == f"h{h}"]
            assert len(in_h) == 20  # 4 groups drawn per stratum
        # each drawn group appears as a whole (chunks of 5, ascending, one group each)
        for c in range(0, 60, 5):
            chunk = idx[c : c + 5]
            assert len(set(groups[chunk])) == 1
            assert list(chunk) == sorted(chunk)
            assert len(set(chunk)) == 5


def test_cluster_indices_deterministic():
    groups, strata = _fixture_groups()
    a = stats.cluster_indices(groups, strata, 8, seed=9)
    b = stats.cluster_indices(groups, strata, 8, seed=9)
    c = stats.cluster_indices(groups, strata, 8, seed=10)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert any(not np.array_equal(x, y) for x, y in zip(a, c, strict=True))


def test_cluster_indices_patient_level_draws_same_patients():
    groups, strata = _fixture_groups()
    slide_sets = stats.cluster_indices(groups, strata, 12, seed=7)
    pat_groups, first = np.unique(groups, return_index=True)
    pat_strata = strata[first]
    # one row per patient, in sorted-id order == the row order of np.unique
    pat_sets = stats.cluster_indices(pat_groups, pat_strata, 12, seed=7)
    for s_idx, p_idx in zip(slide_sets, pat_sets, strict=True):
        slide_patients = [groups[i] for i in s_idx[::5]]
        assert slide_patients == [pat_groups[i] for i in p_idx]


def test_bootstrap_flags_and_percentiles():
    sets = [np.array([i]) for i in range(1000)]
    vals = np.arange(1000, dtype=float)

    def make(bad):
        def stat(v):
            x = float(v[0])
            return math.nan if x in bad else x

        return stat

    bad2 = set(range(0, 1000, 50))  # 20 of 1000 = 2 %
    r = stats.bootstrap(make(bad2), sets, vals)
    assert r.n_undefined == 20 and r.flagged
    defined = np.array([v for v in vals if v not in bad2])
    lo, hi = np.percentile(defined, [2.5, 97.5])
    assert (r.lo, r.hi) == (pytest.approx(lo), pytest.approx(hi))

    bad05 = set(range(0, 1000, 200))  # 5 of 1000 = 0.5 %
    r = stats.bootstrap(make(bad05), sets, vals)
    assert r.n_undefined == 5 and not r.flagged


def test_bootstrap_point_is_full_data_statistic():
    vals = np.arange(10.0)
    sets = [np.array([0, 1, 2]), np.array([3, 4, 5])]
    r = stats.bootstrap(lambda v: float(v.mean()), sets, vals)
    assert r.point == pytest.approx(4.5)


def test_triage_threshold_111_positives():
    rng = np.random.default_rng(2)
    pos = rng.permutation(111) / 111 + 0.5
    neg = rng.random(200) * 0.4
    y = np.r_[np.ones(111, int), np.zeros(200, int)]
    p = np.r_[pos, neg]
    t = stats.triage_threshold(y, p)
    assert (pos >= t).sum() == 106
    higher = np.sort(pos[pos > t])[0]
    assert (pos >= higher).sum() == 105


def test_triage_threshold_ties_and_34():
    y = np.r_[np.ones(10, int), np.zeros(5, int)]
    p = np.r_[[0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.5, 0.5], np.zeros(5)]
    t = stats.triage_threshold(y, p)  # k = 10 -> 10th largest = 0.5; both tied count
    assert t == 0.5 and (p[y == 1] >= t).sum() == 10
    pos = np.arange(34) / 34.0
    t = stats.triage_threshold(np.ones(34, int), pos)
    assert (pos < t).sum() <= 1 and (pos >= t).sum() >= 33


def test_flagging_threshold_159_negatives():
    rng = np.random.default_rng(4)
    neg = rng.permutation(159) / 159.0
    y = np.r_[np.zeros(159, int), np.ones(20, int)]
    p = np.r_[neg, rng.random(20)]
    t = stats.flagging_threshold(y, p)
    assert (neg < t).sum() >= 152
    assert (neg < np.nextafter(t, -np.inf)).sum() == 151


def test_sens_spec():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.6, 0.9])
    assert stats.sens_spec(y, p, 0.6) == (1.0, 0.5)
    se, sp = stats.sens_spec(np.ones(3, int), np.arange(3.0), 1.0)
    assert se == pytest.approx(2 / 3) and math.isnan(sp)


def _logistic_draw(n, a, b, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(a + b * x)))).astype(int)
    return x, y


def test_fit_logistic_recovers_truth_and_matches_sklearn():
    x, y = _logistic_draw(2000, -0.5, 1.7, 11)
    fit = stats.fit_logistic(x, y)
    assert fit.converged and not fit.separated
    assert abs(fit.intercept + 0.5) < 0.15 and abs(fit.slope - 1.7) < 0.15
    lr = LogisticRegression(alpha=0.0, tol=1e-12, max_iter=1000).fit(x[:, None], y)
    assert fit.intercept == pytest.approx(lr.intercept_[0], abs=1e-5)
    assert fit.slope == pytest.approx(lr.coef_[0, 0], abs=1e-5)


def test_fit_logistic_offset_matches_direct_maximisation():
    x, y = _logistic_draw(500, -0.3, 1.0, 12)

    def nll(a):
        z = a + x
        return float(np.sum(np.logaddexp(0, z) - y * z))

    ref = minimize_scalar(nll, bracket=(-1, 1), tol=1e-12).x
    fit = stats.fit_logistic(x, y, slope=False)
    assert fit.slope == 1.0 and fit.converged
    assert fit.intercept == pytest.approx(ref, abs=1e-6)
    off = stats.fit_logistic(np.zeros_like(x), y, offset=x, slope=False)
    assert off.intercept == pytest.approx(ref, abs=1e-6)


def test_fit_logistic_separated():
    x = np.array([-2.0, -1.0, 1.0, 2.0])
    y = np.array([0, 0, 1, 1])
    fit = stats.fit_logistic(x, y)
    assert fit.separated and not fit.converged
    assert math.isnan(fit.intercept) and math.isnan(fit.slope)
    rev = stats.fit_logistic(x, 1 - y)
    assert rev.separated


def test_calibration_of_calibrated_draws():
    rng = np.random.default_rng(13)
    p = rng.uniform(0.02, 0.98, 20000)
    y = (rng.random(20000) < p).astype(int)
    c = stats.calibration(y, np.log(p / (1 - p)))
    assert abs(c["intercept"]) < 0.05
    assert abs(c["slope"] - 1) < 0.05
    assert c["brier"] == pytest.approx(np.mean(p * (1 - p)), abs=0.005)
    assert stats.calibration(y, np.log(p / (1 - p)), p)["brier"] == float(np.mean((p - y) ** 2))


def _statsmodels_calibration(y, lp):
    """An independent fit (statsmodels' GLM, binomial): the intercept with lp as the offset, and the slope of lp."""
    import statsmodels.api as sm
    binomial = sm.families.Binomial()
    intercept = sm.GLM(y, np.ones((len(y), 1)), family=binomial, offset=lp).fit(tol=1e-12).params[0]
    slope = sm.GLM(y, sm.add_constant(lp), family=binomial).fit(tol=1e-12).params[1]
    return float(intercept), float(slope)


def test_calibration_is_fitted_on_the_linear_predictor_as_statsmodels_fits_it():
    rng = np.random.default_rng(31)
    lp = rng.normal(0.4, 2.5, 400)
    y = (rng.random(400) < 1 / (1 + np.exp(-(-0.3 + 0.7 * lp)))).astype(int)
    c = stats.calibration(y, lp)
    intercept, slope = _statsmodels_calibration(y, lp)
    assert c["intercept"] == pytest.approx(intercept, abs=1e-8) and c["slope"] == pytest.approx(slope, abs=1e-8)
    assert c["brier"] == pytest.approx(float(np.mean((1 / (1 + np.exp(-lp)) - y) ** 2)), abs=1e-15)
    sk = LogisticRegression(alpha=0.0, tol=1e-12, max_iter=10_000).fit(lp[:, None], y)
    assert c["slope"] == pytest.approx(float(sk.coef_[0, 0]), abs=1e-6)


def test_calibration_of_very_confident_predictions_is_not_biased_by_clipping():
    # an overconfident model, |lp| often above 20 (true slope 0.1): the old fit on logit(clip(p, 1e-7, 1 - 1e-7))
    # moved every |lp| above 16.1 to 16.1 and so overstated the slope by half
    rng = np.random.default_rng(32)
    lp = rng.normal(0.0, 30.0, 600)
    y = (rng.random(600) < 1 / (1 + np.exp(-(0.2 + 0.1 * lp)))).astype(int)
    assert (np.abs(lp) > 20).sum() > 250
    c = stats.calibration(y, lp)
    intercept, slope = _statsmodels_calibration(y, lp)
    assert c["intercept"] == pytest.approx(intercept, abs=1e-8) and c["slope"] == pytest.approx(slope, abs=1e-8)
    assert c["slope"] == pytest.approx(0.1, abs=0.02)
    p = np.clip(1 / (1 + np.exp(-lp)), 1e-7, 1 - 1e-7)
    clipped = stats.fit_logistic(np.log(p / (1 - p)), y)
    assert clipped.slope - c["slope"] > 0.03                 # what the clipping did


def test_lowess_curve_on_diagonal_and_nan_outside():
    rng = np.random.default_rng(14)
    p = rng.uniform(0.05, 0.95, 5000)
    y = (rng.random(5000) < p).astype(int)
    grid = np.linspace(0.1, 0.9, 9)
    curve = stats.lowess_curve(y, p, grid)
    assert np.all(np.abs(curve - grid) < 0.06)
    out = stats.lowess_curve(y, p, np.array([0.0, 0.5, 1.0]))
    assert math.isnan(out[0]) and math.isnan(out[2]) and not math.isnan(out[1])


def test_percentile_ci_is_exact():
    v = np.random.default_rng(21).normal(size=777)
    assert stats.percentile_ci(v) == tuple(np.percentile(v, [2.5, 97.5]))


def test_thresholds_nan_for_an_empty_class():
    assert math.isnan(stats.triage_threshold(np.zeros(4, int), np.arange(4.0)))
    assert math.isnan(stats.flagging_threshold(np.ones(4, int), np.arange(4.0)))


def test_fit_logistic_one_class_is_nan():
    fit = stats.fit_logistic(np.arange(5.0), np.ones(5, int))
    assert math.isnan(fit.intercept) and math.isnan(fit.slope)
    assert not fit.converged and not fit.separated


def test_delong_with_fewer_than_two_per_class():
    a, lo, hi = stats.delong(np.array([0, 0, 1]), np.array([0.1, 0.4, 0.9]))
    assert a == 1.0 and math.isnan(lo) and math.isnan(hi)


def test_fit_logistic_quasi_separation_boundary():
    x = np.array([-1.0, 0.0, 0.0, 1.0])
    y = np.array([0, 0, 1, 1])  # max(x|y=0) == min(x|y=1)
    assert stats.fit_logistic(x, y).separated


def _firth_oracle(x, y):
    from scipy.optimize import minimize
    design = np.column_stack([np.ones_like(x), x])

    def neg(beta):
        eta = design @ beta
        mu = 1 / (1 + np.exp(-eta))
        ll = np.sum(y * eta - np.logaddexp(0, eta))
        return -(ll + 0.5 * np.linalg.slogdet((design * (mu * (1 - mu))[:, None]).T @ design)[1])
    return minimize(neg, np.zeros(2), method="BFGS", options={"gtol": 1e-10}).x


def test_fit_firth_is_finite_under_separation():
    x = np.array([-2.0, -1, -0.5, 1, 2, 3])
    y = np.array([0, 0, 0, 1, 1, 1])
    assert stats.fit_logistic(x, y).separated
    fit = stats.fit_firth(x, y)
    assert fit.converged and not fit.separated and math.isfinite(fit.intercept) and math.isfinite(fit.slope)


def test_fit_firth_matches_an_independent_maximiser():
    rng = np.random.default_rng(2)
    sets = [(np.array([-2.0, -1, -0.5, 1, 2, 3]), np.array([0, 0, 0, 1, 1, 1]))]
    x = rng.normal(0, 1.5, 40)
    sets.append((x, (rng.random(40) < 1 / (1 + np.exp(-(0.3 + x)))).astype(int)))
    for x, y in sets:
        fit = stats.fit_firth(x, y)
        oracle = _firth_oracle(x, y.astype(float))
        assert fit.intercept == pytest.approx(oracle[0], abs=1e-5)
        assert fit.slope == pytest.approx(oracle[1], abs=1e-5)


def test_fit_firth_agrees_with_maximum_likelihood_on_large_samples():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1.5, 5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-(-0.5 + 1.7 * x)))).astype(int)
    f, ml = stats.fit_firth(x, y), stats.fit_logistic(x, y)
    assert f.intercept == pytest.approx(ml.intercept, abs=0.02) and f.slope == pytest.approx(ml.slope, abs=0.02)


def test_fit_firth_nan_with_one_class():
    fit = stats.fit_firth(np.arange(4.0), np.ones(4))
    assert not fit.converged and math.isnan(fit.intercept)

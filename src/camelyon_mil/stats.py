"""The SAP's statistics (§4.1, §6.5, §7.3): own code, tested against scikit-learn and against synthetic data
with known values (spec §8)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import special as _special
from scipy import stats as _sps
from statsmodels.nonparametric.smoothers_lowess import lowess

from .config import FLAG_SPECIFICITY, LOWESS_FRAC, TRIAGE_SENSITIVITY, UNDEFINED_FLAG_FRACTION


@dataclass(frozen=True)
class BootResult:
    point: float  # stat on the full data
    lo: float
    hi: float
    n_undefined: int  # resamples where stat was nan, left out
    flagged: bool  # n_undefined / len(index_sets) > UNDEFINED_FLAG_FRACTION (0.01)


@dataclass(frozen=True)
class LogisticFit:
    intercept: float
    slope: float  # 1.0 when slope=False (offset model)
    converged: bool
    separated: bool  # complete or quasi-complete separation: no finite maximum


def _arrays(y, s) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y).astype(int), np.asarray(s, dtype=float)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC, ties count 1/2; nan if a class is empty."""
    y, s = _arrays(y, s)
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = _sps.rankdata(s)  # average ranks
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _delong_components(y: np.ndarray, s: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast DeLong: (auc, V10 per positive, V01 per negative)."""
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    tx, ty, tz = _sps.rankdata(pos), _sps.rankdata(neg), _sps.rankdata(np.r_[pos, neg])
    v10 = (tz[:m] - tx) / n
    v01 = 1.0 - (tz[m:] - ty) / m
    return float(v10.mean()), v10, v01


def _delong_variance(y, s) -> float:
    y, s = _arrays(y, s)
    _, v10, v01 = _delong_components(y, s)
    if len(v10) < 2 or len(v01) < 2:
        return math.nan
    return float(np.var(v10, ddof=1) / len(v10) + np.var(v01, ddof=1) / len(v01))


def delong(y, s, level: float = 0.95) -> tuple[float, float, float]:
    """(auc, lo, hi): DeLong variance, normal CI clipped to [0, 1]."""
    y, s = _arrays(y, s)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return math.nan, math.nan, math.nan
    theta = auc(y, s)
    var = _delong_variance(y, s)
    if math.isnan(var):
        return theta, math.nan, math.nan
    half = float(_sps.norm.ppf(0.5 + level / 2)) * math.sqrt(max(var, 0.0))
    return theta, max(0.0, theta - half), min(1.0, theta + half)


def stratified_indices(y, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n): resample within each class; each row keeps the class counts."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(y == c) for c in np.unique(y)]
    out = np.empty((n_boot, len(y)), dtype=np.int64)
    for r in range(n_boot):
        out[r] = np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in classes])
    return out


def cluster_indices(groups, strata, n_boot: int, seed: int) -> list[np.ndarray]:
    """Resample groups (patients) with replacement within each stratum (hospital).

    One rng for all resamples; for resample r, strata in sorted order; within a stratum, as many groups
    as it has are drawn from its sorted unique groups; each item is the concatenation, in draw order, of
    the slide indices of the drawn groups (ascending within a group).
    """
    groups, strata = np.asarray(groups), np.asarray(strata)
    rng = np.random.default_rng(seed)
    plan = []
    for st in np.unique(strata):
        in_st = strata == st
        uniq = np.unique(groups[in_st])
        members = {g: np.flatnonzero(in_st & (groups == g)) for g in uniq}
        plan.append((uniq, members))
    out = []
    for _ in range(n_boot):
        parts = []
        for uniq, members in plan:
            drawn = rng.choice(uniq, size=len(uniq), replace=True)
            parts.extend(members[g] for g in drawn)
        out.append(np.concatenate(parts))
    return out


def percentile_ci(values, level: float = 0.95) -> tuple[float, float]:
    tail = round(50 * (1 - level), 10)
    lo, hi = np.percentile(np.asarray(values, dtype=float), [tail, 100 - tail])
    return float(lo), float(hi)


def bootstrap(stat: Callable[..., float], index_sets: Sequence[np.ndarray], *arrays: np.ndarray) -> BootResult:
    """stat(*[a[idx] for a in arrays]) per index set; nan results are left out and counted."""
    arrays = tuple(np.asarray(a) for a in arrays)
    point = float(stat(*arrays))
    vals = np.array([float(stat(*[a[idx] for a in arrays])) for idx in index_sets])
    defined = vals[~np.isnan(vals)]
    n_undefined = len(vals) - len(defined)
    lo, hi = percentile_ci(defined) if len(defined) else (math.nan, math.nan)
    flagged = n_undefined / len(index_sets) > UNDEFINED_FLAG_FRACTION if len(index_sets) else False
    return BootResult(point, lo, hi, n_undefined, flagged)


def triage_threshold(y, p, sensitivity: float = TRIAGE_SENSITIVITY) -> float:
    """Highest t at which at least ceil(sensitivity * n_pos) positives score >= t."""
    y, p = _arrays(y, p)
    pos = np.sort(p[y == 1])[::-1]
    if len(pos) == 0:
        return math.nan
    k = math.ceil(sensitivity * len(pos) - 1e-9)
    return float(pos[k - 1])


def flagging_threshold(y, p, specificity: float = FLAG_SPECIFICITY) -> float:
    """Lowest t at which at least ceil(specificity * n_neg) negatives score below t."""
    y, p = _arrays(y, p)
    neg = np.sort(p[y == 0])
    if len(neg) == 0:
        return math.nan
    k = math.ceil(specificity * len(neg) - 1e-9)
    return float(np.nextafter(neg[k - 1], np.inf))


def sens_spec(y, p, t: float) -> tuple[float, float]:
    """Positive = p >= t; nan for an empty class."""
    y, p = _arrays(y, p)
    pos, neg = p[y == 1], p[y == 0]
    sens = float((pos >= t).mean()) if len(pos) else math.nan
    spec = float((neg < t).mean()) if len(neg) else math.nan
    return sens, spec


_NAN_FIT = LogisticFit(math.nan, math.nan, False, False)


def fit_logistic(x, y, offset=None, slope: bool = True) -> LogisticFit:
    """logit P(y=1) = a + b*x (+ offset), unpenalised Newton-Raphson from 0.

    With slope=False b is fixed at 1 and x is the offset (only a is fitted).
    With an explicit offset and slope=True separation is not checked; non-convergence returns nan with
    separated=False.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return _NAN_FIT
    off = np.zeros_like(x) if offset is None else np.asarray(offset, dtype=float)
    if slope:
        # With an extra offset the separation test on x alone is not valid; non-convergence covers it.
        if offset is None and (x[y == 0].max() <= x[y == 1].min() or x[y == 0].min() >= x[y == 1].max()):
            return LogisticFit(math.nan, math.nan, False, True)
        design = np.column_stack([np.ones_like(x), x])
    else:
        off = off + x
        design = np.ones((len(x), 1))
    beta = np.zeros(design.shape[1])
    converged = False
    with np.errstate(all="ignore"):
        for _ in range(100):
            mu = 1 / (1 + np.exp(-(design @ beta + off)))
            grad = design.T @ (y - mu)
            hess = (design * (mu * (1 - mu))[:, None]).T @ design
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            beta = beta + step
            if np.max(np.abs(step)) < 1e-10:
                converged = True
                break
    if not converged:
        return _NAN_FIT
    return LogisticFit(float(beta[0]), float(beta[1]) if slope else 1.0, True, False)


def fit_firth(x, y) -> LogisticFit:
    """Logistic fit with an intercept and a slope by Firth's penalised likelihood, l(b) + 0.5 log|X'WX| (Firth 1993;
    Heinze & Schemper 2002); finite also under separation. Used only as the pre-specified fallback for a separated
    pooled recalibration (docs/data/deviations.csv, entry 1).

    Newton-Raphson on the modified score U* = X'(y - p + h(0.5 - p)), h the hat-matrix diagonal; each step is
    b += (X'WX)^-1 U*, halved (at most 10 times) while the penalised log-likelihood decreases; at most 100
    iterations, stop when the step's max-abs < 1e-10. nan with converged=False if it does not converge or a class is
    empty."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return _NAN_FIT
    design = np.column_stack([np.ones_like(x), x])

    def penalised(beta) -> float:
        eta = design @ beta
        ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        mu = 1 / (1 + np.exp(-eta))
        sign, logdet = np.linalg.slogdet((design * (mu * (1 - mu))[:, None]).T @ design)
        return ll + 0.5 * logdet if sign > 0 else -math.inf

    beta = np.zeros(2)
    converged = False
    with np.errstate(all="ignore"):
        for _ in range(100):
            mu = 1 / (1 + np.exp(-(design @ beta)))
            w = mu * (1 - mu)
            info = (design * w[:, None]).T @ design
            try:
                inv = np.linalg.inv(info)
            except np.linalg.LinAlgError:
                break
            h = w * np.einsum("ij,jk,ik->i", design, inv, design)
            step = inv @ (design.T @ (y - mu + h * (0.5 - mu)))
            if not np.all(np.isfinite(step)):
                break
            current = penalised(beta)
            for _ in range(11):
                if penalised(beta + step) >= current:
                    break
                step = step / 2
            beta = beta + step
            if np.max(np.abs(step)) < 1e-10:
                converged = True
                break
    if not converged or not np.all(np.isfinite(beta)):
        return _NAN_FIT
    return LogisticFit(float(beta[0]), float(beta[1]), True, False)


def calibration(y, lp, p=None) -> dict:
    """The calibration intercept (calibration-in-the-large: the slope fixed at 1, lp as the offset) and the calibration
    slope, both fitted on the linear predictor lp itself, never on a clipped logit of the probability (deviations
    entry 8); and the Brier score of the probability p, by default sigmoid(lp)."""
    y, lp = _arrays(y, lp)
    p = _special.expit(lp) if p is None else np.asarray(p, dtype=float)
    return {
        "intercept": fit_logistic(lp, y, slope=False).intercept,
        "slope": fit_logistic(lp, y).slope,
        "brier": float(np.mean((p - y) ** 2)),
    }


def lowess_curve(y, p, grid) -> np.ndarray:
    """statsmodels lowess (frac=LOWESS_FRAC, 0.75; it=0), interpolated on grid; nan outside the range of p."""
    y, p = _arrays(y, p)
    grid = np.asarray(grid, dtype=float)
    fit = lowess(y, p, frac=LOWESS_FRAC, it=0, return_sorted=True)
    out = np.interp(grid, fit[:, 0], fit[:, 1])
    out[(grid < p.min()) | (grid > p.max())] = math.nan
    return out

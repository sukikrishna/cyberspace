"""Power-law fits ``y = A * x**b`` with seed-level bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np


def fit_power_law(x, y, n_boot: int = 2000, seed: int = 0, stat=np.median) -> dict:
    """Fit log(stat(y | x)) = log A + b log x.

    ``x`` and ``y`` are per-run arrays. Runs are resampled within each x level, the
    statistic is recomputed, and the line is refit to get bootstrap CIs on b.
    Non-finite y are dropped. Returns exponent, prefactor, CI and R^2.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & (y > 0) & (x > 0)
    x, y = x[m], y[m]
    levels = np.unique(x)
    if len(levels) < 2:
        return {"b": np.nan, "A": np.nan, "ci": (np.nan, np.nan), "r2": np.nan, "n": int(m.sum())}
    groups = [y[x == lv] for lv in levels]

    def _fit(gs):
        lx = np.log(levels)
        ly = np.log([stat(g) for g in gs])
        b, la = np.polyfit(lx, ly, 1)
        pred = la + b * lx
        ss = ((ly - ly.mean()) ** 2).sum()
        r2 = 1 - ((ly - pred) ** 2).sum() / ss if ss > 0 else np.nan
        return b, np.exp(la), r2

    b, A, r2 = _fit(groups)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        gs = [g[rng.integers(0, len(g), len(g))] for g in groups]
        bs.append(_fit(gs)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"b": float(b), "A": float(A), "ci": (float(lo), float(hi)), "r2": float(r2), "n": int(m.sum())}


def binom_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n * n)) / den
    return (float(c - h), float(c + h))


FORMS = {
    # name: (transform of x, transform of y, inverse of y-transform)
    "power law": (np.log, np.log, np.exp),
    "exponential": (lambda v: v, np.log, np.exp),
    "log-linear": (np.log, lambda v: v, lambda v: v),
}


def compare_forms(x, y, stat=np.median) -> dict:
    """Compare functional forms on level statistics by out-of-sample prediction.

    For each form, fit on all x levels but one and predict the held-out level
    (leave-one-level-out), and separately fit on all but the largest level and
    extrapolate to it. Errors are |log(pred / observed)|, so they read as
    multiplicative error and are comparable across forms.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & (y > 0) & (x > 0)
    x, y = x[m], y[m]
    levels = np.unique(x)
    obs = np.array([stat(y[x == lv]) for lv in levels])
    out = {}
    for name, (tx, ty, inv) in FORMS.items():
        def pred(train, test):
            b, a = np.polyfit(tx(levels[train]), ty(obs[train]), 1)
            p = inv(a + b * tx(levels[test]))
            return np.where(p > 0, p, np.nan)
        idx = np.arange(len(levels))
        lolo = [abs(np.log(pred(idx != i, np.array([i]))[0] / obs[i])) for i in idx]
        ext = abs(np.log(pred(idx < len(levels) - 1, np.array([len(levels) - 1]))[0] / obs[-1]))
        out[name] = {"lolo_mean_abs_log_err": float(np.nanmean(lolo)), "extrapolation_abs_log_err": float(ext)}
    best = min(out, key=lambda k: np.nan_to_num(out[k]["lolo_mean_abs_log_err"], nan=np.inf))
    return {"forms": out, "best_lolo": best, "n_levels": int(len(levels))}

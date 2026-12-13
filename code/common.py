import numpy as np, pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

def hp_cycle(x, lam):
    """Two-sided HP filter cycle (standard)."""
    x = np.asarray(x, float); n = len(x)
    e = np.ones(n)
    D = sparse.spdiags([e, -2 * e, e], [0, 1, 2], n - 2, n)
    I = sparse.identity(n)
    trend = spsolve((I + lam * D.T @ D).tocsc(), x)
    return x - trend

def hp_cycle_onesided(x, lam, min_obs=60):
    """One-sided (real-time) HP cycle: at each t, run HP on x[:t+1] and keep last cycle value."""
    x = np.asarray(x, float); out = np.full(len(x), np.nan)
    for t in range(min_obs - 1, len(x)):
        out[t] = hp_cycle(x[:t + 1], lam)[-1]
    return out

def r2_os(y, f, b):
    return 1 - np.sum((y - f) ** 2) / np.sum((y - b) ** 2)

def clark_west(y, f, b, nw_lags=0):
    """Clark-West (2007) MSPE-adjusted test; H1: model beats nested benchmark. Returns (t, one-sided p)."""
    from scipy.stats import norm
    fadj = (y - b) ** 2 - ((y - f) ** 2 - (b - f) ** 2)
    n = len(fadj); m = fadj.mean(); u = fadj - m
    v = np.sum(u * u) / n
    for L in range(1, nw_lags + 1):
        w = 1 - L / (nw_lags + 1); v += 2 * w * np.sum(u[L:] * u[:-L]) / n
    t = m / np.sqrt(v / n)
    return t, 1 - norm.cdf(t)

def cer_gain(y_ex, f, b, rf, var_hat, gamma=3.0, wmin=0.0, wmax=1.5):
    """Annualised certainty-equivalent return gain (in %) of a mean-variance investor using f vs b (Campbell-Thompson 2008)."""
    def cer(fc):
        w = np.clip(fc / (gamma * var_hat), wmin, wmax)
        rp = rf + w * y_ex
        return np.mean(rp) - 0.5 * gamma * np.var(rp)
    return 1200 * (cer(f) - cer(b))

def sharpe(x, periods):
    x = np.asarray(x); return np.sqrt(periods) * x.mean() / x.std(ddof=1)

def shapley(values, k):
    """values: dict frozenset(on-channels)->metric. Returns Shapley value per channel of (v(S)-v(empty))."""
    from itertools import combinations
    from math import factorial
    phi = np.zeros(k)
    for i in range(k):
        others = [j for j in range(k) if j != i]
        for r in range(len(others) + 1):
            for S in combinations(others, r):
                S = frozenset(S); w = factorial(len(S)) * factorial(k - len(S) - 1) / factorial(k)
                phi[i] += w * (values[S | {i}] - values[S])
    return phi

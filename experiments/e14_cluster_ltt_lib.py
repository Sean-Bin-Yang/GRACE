"""Functions of e14_cluster_ltt.py (copied verbatim) so other scripts can import them without running E14."""
import math, numpy as np
from scipy.stats import beta
from revlib import ALPHA, DELTA, GRID100

def cp_up(k, n, d):
    if n <= 0: return 1.0
    if k >= n: return 1.0
    return float(beta.ppf(1 - d, k + 1, n - k))

def icc(err, g):
    # one-way ANOVA ICC estimator for a binary outcome
    labs, inv = np.unique(g, return_inverse=True)
    G = len(labs); n = len(err)
    if G < 2 or n <= G: return 0.0
    m = np.bincount(inv); s = np.bincount(inv, err); mu = err.mean()
    msb = np.sum(m * (s / m - mu) ** 2) / (G - 1)
    msw = (np.sum(err ** 2) - np.sum(s ** 2 / m)) / (n - G)
    m0 = (n - np.sum(m ** 2) / n) / (G - 1)
    r = (msb - msw) / (msb + (m0 - 1) * msw) if (msb + (m0 - 1) * msw) > 0 else 0.0
    return float(min(max(r, 0.0), 1.0))

def ltt_cluster(conf, corr, cell, comp=None):
    d = DELTA / len(GRID100); best = math.inf
    for t in GRID100:
        a = conf >= t; n = int(a.sum())
        if n == 0: continue
        err = 1.0 - corr[a]; k = err.sum()
        rho = icc(err, cell[a]); mbar = n / len(np.unique(cell[a]))
        deff = 1 + (mbar - 1) * rho
        if comp is not None:   # also the shared-entity components; keep the larger deflation
            rho2 = icc(err, comp[a]); mbar2 = n / len(np.unique(comp[a]))
            deff = max(deff, 1 + (mbar2 - 1) * rho2)
        if cp_up(k / deff, n / deff, d) <= ALPHA:
            best = min(best, t)
    return best


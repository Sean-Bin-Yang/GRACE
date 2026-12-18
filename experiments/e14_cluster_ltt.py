"""E14: cluster-robust LTT. Errors of nearby pairs are correlated, so the binomial bound of
LTT is anti-conservative when calibration and deployment come from different spatial blocks
(E12). We deflate the sample by the design effect DEFF = 1 + (m_bar - 1) * rho, where rho is
the intra-cell correlation of the error indicator among accepted calibration pairs (one-way
ANOVA estimator, clipped to [0, 1]) and m_bar the mean accepted pairs per ~1 km cell, and use
CPUpper(k / DEFF, n / DEFF, delta / |T|) over the same fixed 100-point grid. Evaluated on the
E12 random / entity-disjoint / spatial-block re-splits (200 each)."""
import sys, csv, math, json, numpy as np
from scipy.stats import beta
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from revlib import *
R = 200; CELL = 0.01
rng = np.random.default_rng(7)   # same seed as E12 -> identical splits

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

out = {}
for c in CITIES:
    vrows = list(csv.DictReader(open(f'{ROOT}/data/KGC/{c}/valid.csv')))
    v = val(c); trows = J(f'phase_b_full_rows_{c}.json')['rows']
    conf = np.array(v['valid_probs'] + [float(r['cheap_prob']) for r in trows])
    corr = np.array(v['valid_correct'] + [int(r['cheap_pred'] == r['true_label']) for r in trows], float)
    lat = np.array([float(r['h_latitude']) for r in vrows] + [float(r['lat_h']) for r in trows])
    lon = np.array([float(r['h_longitude']) for r in vrows] + [float(r['lon_h']) for r in trows])
    heads = [r['h_id'] for r in vrows] + [r['id_h'] for r in trows]
    tails = [r['t_id'] for r in vrows] + [r['id_t'] for r in trows]
    n = len(conf)
    cellname = [f'{int(math.floor(a / CELL))}_{int(math.floor(b / CELL))}' for a, b in zip(lat, lon)]
    cell = np.unique(cellname, return_inverse=True)[1]
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for h, t in zip(heads, tails): par[f(h)] = f(t)
    comp = np.unique([f(h) for h in heads], return_inverse=True)[1]
    units = {'random': np.arange(n), 'entity_disjoint': comp, 'spatial_block': cell}
    out[c] = {}
    for name, u in units.items():
        nu = u.max() + 1; res = {'standard': [], 'cluster': [], 'cluster_both': []}
        for _ in range(R):
            side = rng.random(nu) < 0.5; cal = side[u]; ev = ~cal
            for kind in res:
                if kind == 'standard': tau = ltt_threshold(conf[cal], corr[cal], grid=GRID100)
                elif kind == 'cluster': tau = ltt_cluster(conf[cal], corr[cal], cell[cal])
                else: tau = ltt_cluster(conf[cal], corr[cal], cell[cal], comp[cal])
                acc = ev & (conf >= tau); cov = acc.sum() / ev.sum()
                risk = 1 - corr[acc].mean() if acc.any() else 0.0
                res[kind].append((cov, risk))
        out[c][name] = {k: {'coverage': float(np.mean([x[0] for x in v])), 'risk': float(np.mean([x[1] for x in v])),
                            'viol': float(np.mean([x[1] > ALPHA for x in v]))} for k, v in res.items()}
        print(c, name, json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out[c][name].items()}), flush=True)
json.dump(out, open('results/e14_cluster_ltt.json', 'w'), indent=1)

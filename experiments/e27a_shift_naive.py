"""E27a: does calibrated acceptance keep a reliability
advantage over simple confidence rules under realistic shift? Same pooled valid+test pairs and
the SAME 200 random / entity-disjoint / spatial-block re-splits as E12/E14 (rng seed 7, unit
draws consumed in the same order). Acceptance rules fitted on the calibration half:
  ltt        : Bonferroni LTT over the fixed 100-point grid (deployed)
  ltt_adj    : design-effect adjusted LTT (cell + shared-entity components; E14 'cluster_both')
  naive      : largest-coverage grid threshold whose EMPIRICAL calibration risk <= alpha
  fixed_0.90 / fixed_0.95 : plain confidence cascade with a hand-picked threshold
Per rule: mean coverage, mean accepted risk, share of splits with accepted risk > alpha, and
precision of accepted POSITIVE predictions (the triples that enter the KG)."""
import sys, csv, math, json, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from revlib import *
from e14_cluster_ltt_lib import ltt_cluster
R = 200; CELL = 0.01
rng = np.random.default_rng(7)


def naive(conf, corr):
    best = math.inf
    for t in GRID100:
        a = conf >= t
        if a.any() and 1 - corr[a].mean() <= ALPHA:
            best = t
    return best


out = {}
for c in CITIES:
    vrows = list(csv.DictReader(open(f'{ROOT}/data/KGC/{c}/valid.csv')))
    v = val(c); trows = J(f'phase_b_full_rows_{c}.json')['rows']
    vp = J(f'phase_c_valid_preds_{c}.json')
    conf = np.array(v['valid_probs'] + [float(r['cheap_prob']) for r in trows])
    corr = np.array(v['valid_correct'] + [int(r['cheap_pred'] == r['true_label']) for r in trows], float)
    pred = np.array(list(vp['valid_pred']) + [int(r['cheap_pred']) for r in trows])
    lat = np.array([float(r['h_latitude']) for r in vrows] + [float(r['lat_h']) for r in trows])
    lon = np.array([float(r['h_longitude']) for r in vrows] + [float(r['lon_h']) for r in trows])
    heads = [r['h_id'] for r in vrows] + [r['id_h'] for r in trows]
    tails = [r['t_id'] for r in vrows] + [r['id_t'] for r in trows]
    n = len(conf)
    cell = np.unique([f'{int(math.floor(a / CELL))}_{int(math.floor(b / CELL))}' for a, b in zip(lat, lon)],
                     return_inverse=True)[1]
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for h, t in zip(heads, tails): par[f(h)] = f(t)
    comp = np.unique([f(h) for h in heads], return_inverse=True)[1]
    units = {'random': np.arange(n), 'entity_disjoint': comp, 'spatial_block': cell}
    rules = {'ltt': lambda cf, cr, m: ltt_threshold(cf, cr, grid=GRID100),
             'ltt_adj': lambda cf, cr, m: ltt_cluster(cf, cr, cell[m], comp[m]),
             'naive': lambda cf, cr, m: naive(cf, cr),
             'fixed_0.90': lambda cf, cr, m: 0.90, 'fixed_0.95': lambda cf, cr, m: 0.95}
    out[c] = {}
    for name, u in units.items():
        nu = u.max() + 1; res = {k: [] for k in rules}
        for _ in range(R):
            side = rng.random(nu) < 0.5; cal = side[u]; ev = ~cal
            for k, fn in rules.items():
                tau = fn(conf[cal], corr[cal], cal)
                acc = ev & (conf >= tau); pos = acc & (pred > 0)
                res[k].append((acc.sum() / ev.sum(), 1 - corr[acc].mean() if acc.any() else 0.0,
                               corr[pos].mean() if pos.any() else float('nan')))
        out[c][name] = {k: {'coverage': float(np.mean([x[0] for x in v])),
                            'risk': float(np.mean([x[1] for x in v])),
                            'viol': float(np.mean([x[1] > ALPHA for x in v])),
                            'pos_precision': float(np.nanmean([x[2] for x in v]))} for k, v in res.items()}
        print(c, name, json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out[c][name].items()}),
              flush=True)
json.dump(out, open('results/e27a_shift_naive.json', 'w'), indent=1)

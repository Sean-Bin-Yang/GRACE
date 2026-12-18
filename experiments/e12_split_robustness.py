"""Robustness of LTT risk control to the split protocol. Pool the target city's
validation and test pairs (cheap-tier predictions of the same trained model) and re-split
them 200 times into calibration / evaluation halves by
  random        : pairs assigned independently (exchangeable baseline),
  entity-disjoint: connected components of the shared-entity graph assigned as units, so
                   no POI appears on both sides,
  spatial-block : ~1 km grid cells (by head coordinates) assigned as units, so calibration
                   and evaluation come from different neighbourhoods.
LTT (Bonferroni over the fixed 100-point grid, alpha=5%, delta=10%) is run on the
calibration half; we report mean coverage, mean accepted risk and the share of splits whose
accepted risk on the evaluation half exceeds alpha. Cheap-tier only (no LLM needed)."""
import sys, csv, json, math, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from revlib import *
R = 200; CELL = 0.01   # degrees (~1.1 km)
rng = np.random.default_rng(7)
grid = GRID100

def ltt(conf, corr):
    return ltt_threshold(conf, corr, grid=grid)

out = {}
for c in CITIES:
    vrows = list(csv.DictReader(open(f'{ROOT}/data/KGC/{c}/valid.csv')))
    v = val(c); trows = J(f'phase_b_full_rows_{c}.json')['rows']
    conf = np.array(v['valid_probs'] + [float(r['cheap_prob']) for r in trows])
    corr = np.array(v['valid_correct'] + [int(r['cheap_pred'] == r['true_label']) for r in trows])
    lat = np.array([float(r['h_latitude']) for r in vrows] + [float(r['lat_h']) for r in trows])
    lon = np.array([float(r['h_longitude']) for r in vrows] + [float(r['lon_h']) for r in trows])
    heads = [r['h_id'] for r in vrows] + [r['id_h'] for r in trows]
    tails = [r['t_id'] for r in vrows] + [r['id_t'] for r in trows]
    n = len(conf)
    # units
    cell = [f'{int(math.floor(a / CELL))}_{int(math.floor(b / CELL))}' for a, b in zip(lat, lon)]
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for h, t in zip(heads, tails): par[f(h)] = f(t)
    comp = [f(h) for h in heads]
    units = {'random': np.arange(n), 'entity_disjoint': np.unique(comp, return_inverse=True)[1],
             'spatial_block': np.unique(cell, return_inverse=True)[1]}
    out[c] = {}
    for name, u in units.items():
        nu = u.max() + 1; covs, risks, viol = [], [], 0
        for _ in range(R):
            side = rng.random(nu) < 0.5
            cal = side[u]; ev = ~cal
            tau = ltt(conf[cal], corr[cal])
            acc = ev & (conf >= tau)
            cov = acc.sum() / ev.sum()
            risk = 1 - corr[acc].mean() if acc.any() else 0.0
            covs.append(cov); risks.append(risk); viol += risk > ALPHA
        out[c][name] = {'units': int(nu), 'coverage': float(np.mean(covs)), 'risk': float(np.mean(risks)),
                        'viol': viol / R}
        print(c, name, {k: round(x, 4) if isinstance(x, float) else x for k, x in out[c][name].items()}, flush=True)
json.dump(out, open('results/e12_split_robustness.json', 'w'), indent=1)

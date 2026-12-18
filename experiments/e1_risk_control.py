"""Risk-control curve. Pool each city's cheap-tier validation + test
predictions, redraw calibration/test splits of the original sizes R times, and for
each target alpha record realized test selective risk, the violation frequency
Pr[risk > alpha] (LTT promises <= delta = 0.1), and coverage.
'pop_viol' judges the population risk (risk of the selected tau on the whole pool,
from which both splits are drawn) -- the quantity LTT controls; 'viol' uses the
finite test split and so also contains test-sampling noise.
Gates: LTT-Bonferroni (deployed), LTT fixed-sequence, naive empirical threshold."""
import json, numpy as np
from revlib import *

ALPHAS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30]
R = 500
rng = np.random.default_rng(0)


def naive(conf, correct, alpha):
    o = np.argsort(-conf, kind='stable'); r = np.cumsum(1 - correct[o]) / np.arange(1, len(o) + 1)
    ok = np.nonzero(r <= alpha)[0]
    return float(conf[o][ok.max()]) if len(ok) else math.inf


out = {}
for c in CITIES:
    v, e = val(c), exp(c)
    conf = np.array(v['valid_probs'] + e['test_probs_cheap'])
    corr = np.array(v['valid_correct'] + [int(p == t) for p, t in zip(e['test_pred_cheap'], e['test_true'])])
    nv = len(v['valid_probs'])
    res = {g: {a: {'risk': [], 'cov': [], 'viol': [], 'pop_risk': [], 'pop_viol': []} for a in ALPHAS} for g in ('bonferroni', 'fixed_sequence', 'naive')}
    for r in range(R):
        perm = rng.permutation(len(conf)); ci, ti = perm[:nv], perm[nv:]
        for a in ALPHAS:
            for g in res:
                tau = naive(conf[ci], corr[ci], a) if g == 'naive' else ltt_fast(conf[ci], corr[ci], a, method=g)
                acc = conf[ti] >= tau
                n = int(acc.sum()); risk = float(1 - corr[ti][acc].mean()) if n else 0.0
                pa = conf >= tau; pr = float(1 - corr[pa].mean()) if pa.any() else 0.0
                res[g][a]['pop_risk'].append(pr); res[g][a]['pop_viol'].append(pr > a)
                res[g][a]['risk'].append(risk); res[g][a]['cov'].append(n / len(ti)); res[g][a]['viol'].append(risk > a)
    out[c] = {g: {str(a): {k: float(np.mean(x)) for k, x in d.items()} | {'risk_p90': float(np.percentile(d['risk'], 90))}
                  for a, d in gd.items()} for g, gd in res.items()}
    print(c, ' '.join(f"a={a}:risk={out[c]['bonferroni'][str(a)]['risk']:.3f}/viol={out[c]['bonferroni'][str(a)]['pop_viol']:.2f}/cov={out[c]['bonferroni'][str(a)]['cov']:.2f}" for a in ALPHAS), flush=True)
    print('   FS  ', ' '.join(f"{out[c]['fixed_sequence'][str(a)]['pop_viol']:.2f}/{out[c]['fixed_sequence'][str(a)]['cov']:.2f}" for a in ALPHAS))
    print('   NAIVE', ' '.join(f"{out[c]['naive'][str(a)]['pop_viol']:.2f}/{out[c]['naive'][str(a)]['cov']:.2f}" for a in ALPHAS))
json.dump({'alphas': ALPHAS, 'R': R, 'delta': DELTA, 'results': out}, open('results/e1_risk_control.json', 'w'), indent=1)

"""Shared loaders for the 2026-10 revision experiments (CPU only, cached predictions).

Reproduces the deployed GRACE pipeline from cached files:
  LTT-accepted cheap predictions -> LLM (with per-seed safety floor) on escalated
  pairs -> viability gate (Delta_val > 0 on escalated validation pairs) ->
  exact branching + same_as->inside rule.
"""
import os, sys, json, math
import numpy as np
# Repository root (override with GRACE_ROOT) and directory holding the cached predictions
# (override with GRACE_CACHE, e.g. GRACE_CACHE=$GRACE_ROOT to read files you regenerated
# with the GRACE pipeline, which writes them to the repository root).
ROOT = os.environ.get('GRACE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.environ.get('GRACE_CACHE', os.path.join(ROOT, 'cached_predictions'))
sys.path.insert(0, ROOT)
import consistency
from cascade_metrics import prf1
from scipy.stats import beta

CITIES = ['sin', 'tor', 'sea', 'mel']
NAMES = {'sin': 'Singapore', 'tor': 'Toronto', 'sea': 'Seattle', 'mel': 'Melbourne'}
SEEDS10 = list(range(10))
ALPHA, DELTA = 0.05, 0.1
_cache = {}
# v2 switches (unset = original behaviour, all earlier results reproducible):
#   GRACE_GRID=fixed     -> LTT Bonferroni over a threshold grid fixed before seeing labels
#                           (100 points, 0.995 -> 0.50) instead of the distinct validation scores
#   GRACE_METHOD=quotient -> identity-aware (same_as quotient) branching as the default solver
FIXED_GRID = os.environ.get('GRACE_GRID') == 'fixed'
GRID100 = np.round(np.linspace(0.995, 0.50, 100), 4)
METHOD = os.environ.get('GRACE_METHOD', 'exact')


def J(path):
    p = path if os.path.isabs(path) else os.path.join(CACHE, path)
    if p not in _cache:
        _cache[p] = json.load(open(p))
    return _cache[p]


def exp(city):
    e = J(f'phase_b_escalated_{city}.json')
    if not FIXED_GRID:
        return e
    key = ('exp_fixed', city)
    if key not in _cache:
        v = val(city)
        tau = ltt_threshold(v['valid_probs'], v['valid_correct'], grid=GRID100)
        acc = [p >= tau for p in e['test_probs_cheap']]
        _cache[key] = {**e, 'tau': tau, 'accepted': acc, 'n_accepted': int(sum(acc)),
                       'n_escalated': len(acc) - int(sum(acc)),
                       'escalated': [i for i, a in enumerate(acc) if not a]}
    return _cache[key]
def val(city):   return J(f'phase_c_valid_preds_{city}.json')


def safety_floor(city, seed):
    for d in (CACHE, os.path.join(ROOT, 'adapters')):
        p = f'{d}/phase_b_lora_adapter_7b_ms_heldout_{city}_seed{seed}_safety_floor.json'
        if os.path.exists(p):
            return J(p)['tau']
    raise FileNotFoundError(p)


def agent_test(city, seed):
    """LLM predictions on LTT-escalated test pairs: idx -> (pred, conf)."""
    d = J(f'phase_b_agent_ms_{city}_s{seed}.json')['predictions']
    return {r['idx']: (r['agent_pred'], r.get('agent_confidence', 0.5)) for r in d}


def agent_full(city, seed):
    """LLM predictions on ALL test pairs (escalate-everything runs)."""
    p = f'phase_b_agent_fullset_ms_{city}_s{seed}.json'
    if not os.path.exists(os.path.join(CACHE, p)):
        return None
    d = J(p)['predictions']
    return {r['idx']: (r['agent_pred'], r['agent_confidence']) for r in d}


def agent_valid(city, seed):
    f = f'phase_c_valid_agent_{city}.json' if seed == 0 else f'phase_c_valid_agent_{city}_s{seed}.json'
    rows = J(f)['predictions']
    if FIXED_GRID:   # escalated validation pairs under the fixed-grid threshold (a subset)
        tau, vp = exp(city)['tau'], val(city)['valid_probs']
        rows = [r for r in rows if vp[r['idx']] < tau]
    return rows


def delta_val(city, seed, rows=None):
    rows = agent_valid(city, seed) if rows is None else rows
    fl = safety_floor(city, seed)
    if not rows:
        return -1.0
    d = [int((r['agent_pred'] if r['agent_confidence'] >= fl else r['cheap_pred']) == r['true_label'])
         - int(r['cheap_pred'] == r['true_label']) for r in rows]
    return float(np.mean(d))


def cp_upper(k, n, d):
    return 1.0 if n == 0 else (1.0 if k == n else float(beta.ppf(1 - d, k + 1, n - k)))


def ltt_threshold(probs, correct, alpha=ALPHA, delta=DELTA, grid=None, method='bonferroni'):
    """Learn-Then-Test threshold: largest-coverage tau whose CP upper bound <= alpha.
    grid defaults to the distinct confidences (Bonferroni over |grid|)."""
    probs = np.asarray(probs); correct = np.asarray(correct)
    if grid is None:
        grid = GRID100 if FIXED_GRID else np.unique(probs)[::-1]
    order = np.argsort(-probs); sp = probs[order]; err = 1 - correct[order]
    cum = np.concatenate([[0], np.cumsum(err)])
    best = math.inf
    for t in sorted(grid, reverse=True):          # descending = increasing coverage
        n = int(np.searchsorted(-sp, -t, side='right'))
        k = int(cum[n])
        d = delta / len(grid) if method == 'bonferroni' else delta
        ok = cp_upper(k, n, d) <= alpha
        if ok:
            best = t
        elif method == 'fixed_sequence':
            break
    return best


def finalize(y, probs, ids, rule=True, method=None):
    method = METHOD if method is None else method
    y = list(y)
    consistency.solve(y, list(probs), ids, method=method, same_as_inside_rule=rule)
    return y


def f1(y, y_true):
    return prf1(y, y_true)[2] * 100


def cascade(city, seed, accepted, llm=None, use_floor=True, viable=True):
    """Pre-consistency predictions for a routing mask. llm: idx->(pred,conf)."""
    e = exp(city)
    llm = llm if llm is not None else agent_test(city, seed)
    fl = safety_floor(city, seed) if use_floor else -1
    y, pr = [], []
    for i in range(e['n_total']):
        if accepted[i] or not viable:
            y.append(e['test_pred_cheap'][i]); pr.append(e['test_probs_cheap'][i])
        else:
            a, c = llm[i]
            if c >= fl:
                y.append(a); pr.append(c)
            else:
                y.append(e['test_pred_cheap'][i]); pr.append(e['test_probs_cheap'][i])
    return y, pr


def grace_f1(city, seed, rule=True, method='exact', gate='point'):
    e = exp(city)
    dv = delta_val(city, seed)
    viable = dv > 0
    y, pr = cascade(city, seed, e['accepted'], viable=viable)
    return f1(finalize(y, pr, e['ids'], rule, method), e['test_true']), viable


def ltt_fast(conf, correct, alpha=ALPHA, delta=DELTA, method='bonferroni', grid=None):
    """Vectorized equivalent of calibration.calibrate_threshold (Bonferroni over
    the n sorted prefixes). method='fixed_sequence': test the fixed descending grid at
    level delta and stop at the first failure (fixed_sequence_ltt.py).
    Returns tau (+inf if none certified)."""
    conf = np.asarray(conf, float); correct = np.asarray(correct)
    order = np.argsort(-conf, kind='stable'); sc = conf[order]
    k = np.cumsum(1 - correct[order]); m = np.arange(1, len(sc) + 1)
    if method == 'bonferroni' and FIXED_GRID:
        d, best = delta / len(GRID100), math.inf
        for t in GRID100:
            n = int(np.sum(sc >= t)); kk = int(k[n - 1]) if n else 0
            if cp_upper(kk, n, d) <= alpha:
                best = min(best, t) if best != math.inf else t
        return best
    if method == 'bonferroni':
        d = delta / len(sc)
        up = np.where(k == m, 1.0, beta.ppf(1 - d, k + 1, m - k))
        ok = np.nonzero(up <= alpha)[0]
        return float(sc[ok.max()]) if len(ok) else math.inf
    grid = np.round(np.arange(0.995, 0.5, -0.001), 3) if grid is None else grid
    best = math.inf
    for t in grid:
        n = int(np.sum(sc >= t)); kk = int(k[n - 1]) if n else 0
        if cp_upper(kk, n, delta) <= alpha:
            best = t
        else:
            break
    return best

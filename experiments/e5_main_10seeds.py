"""10-seed main/ablation numbers (mean +- std over LoRA seeds 0-9), P/R/F1, LLM call
rate. Configurations (all after the exact branching solver unless noted):
  cheap            : cheap tier only (+ solver)
  cheap_rule       : cheap tier + solver + rule
  cascade          : calibrated cascade, no viability gate, no rule
  cascade_rule     : + same_as->inside rule
  grace            : + viability gate (point rule)     [deployed]
  grace_cons       : viability gate with one-sided 95% bootstrap lower bound
  grace_joint      : deployed GRACE but solver method='joint' (same_as clusters
                     contracted into supernodes before branching)
  escalate_all     : LLM on every pair, solver, no rule, no floor (seeds with fullset runs)
"""
import json, numpy as np
from revlib import *
rng = np.random.default_rng(0)


def prf(y, t):
    return [v * 100 for v in prf1(y, t)]


def cons_viable(c, s, B=2000):
    rows = agent_valid(c, s); fl = safety_floor(c, s)
    d = np.array([int((r['agent_pred'] if r['agent_confidence'] >= fl else r['cheap_pred']) == r['true_label'])
                  - int(r['cheap_pred'] == r['true_label']) for r in rows], float)
    return np.percentile(d[rng.integers(0, len(d), (B, len(d)))].mean(1), 5) > 0


out = {}
for c in CITIES:
    e = exp(c); T = e['test_true']; ids = e['ids']; n = e['n_total']
    res = {k: [] for k in ['cheap', 'cheap_rule', 'cascade', 'cascade_rule', 'grace', 'grace_cons', 'grace_joint', 'escalate_all']}
    calls = {'grace': [], 'grace_cons': [], 'cascade': []}
    for s in SEEDS10:
        yc, pc = cascade(c, s, e['accepted'], viable=False)
        res['cheap'].append(prf(finalize(yc, pc, ids, rule=False), T))
        res['cheap_rule'].append(prf(finalize(yc, pc, ids, rule=True), T))
        ya, pa = cascade(c, s, e['accepted'], viable=True)
        res['cascade'].append(prf(finalize(ya, pa, ids, rule=False), T))
        res['cascade_rule'].append(prf(finalize(ya, pa, ids, rule=True), T))
        v_pt, v_cs = delta_val(c, s) > 0, cons_viable(c, s)
        res['grace'].append(res['cascade_rule'][-1] if v_pt else res['cheap_rule'][-1])
        res['grace_cons'].append(res['cascade_rule'][-1] if v_cs else res['cheap_rule'][-1])
        yg, pg = (ya, pa) if v_pt else (yc, pc)
        res['grace_joint'].append(prf(finalize(yg, pg, ids, rule=False, method='joint'), T))
        esc = e['n_escalated'] / n
        calls['cascade'].append(esc); calls['grace'].append(esc if v_pt else 0.0); calls['grace_cons'].append(esc if v_cs else 0.0)
        full = agent_full(c, s)
        if full is not None:
            y = [full[i][0] for i in range(n)]; p = [full[i][1] for i in range(n)]
            res['escalate_all'].append(prf(finalize(y, p, ids, rule=False), T))
    out[c] = {k: {'n': len(v), 'mean': np.mean(v, 0).tolist() if v else None, 'std': np.std(v, 0, ddof=1).tolist() if len(v) > 1 else None,
                  'per_seed_f1': [x[2] for x in v]} for k, v in res.items()}
    out[c]['llm_call_rate'] = {k: float(np.mean(v)) for k, v in calls.items()}
    print(c, ' | '.join(f"{k}:{out[c][k]['mean'][2]:.2f}±{(out[c][k]['std'] or [0,0,0])[2]:.2f}(n={out[c][k]['n']})" for k in res if out[c][k]['mean']), flush=True)
    print('   calls', out[c]['llm_call_rate'])
json.dump(out, open('results/e5_main_10seeds.json', 'w'), indent=1)

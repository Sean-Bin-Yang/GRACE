"""Combine cheap tier and LLM outputs with the per-seed safety floor,
run identity-aware consistency (quotient branching + same_as->inside rule, single CPU core),
and score the whole replicated graph. Since replicas are disjoint copies, F1 must equal the
K=1 value. Writes stage_c_s<seed>.json and an end-to-end summary.
Usage: GRACE_GRID=fixed GRACE_METHOD=quotient python e20c_merge_stage.py <city> <K> <seed>"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from revlib import safety_floor, consistency, prf1, METHOD, ROOT
E20_DIR = os.environ.get('E20_DIR', os.path.join(ROOT, 'e20_runs'))

c, K, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = f'{E20_DIR}/{c}_k{K}' + os.environ.get('E20_TAG', '') + ('_all' if os.environ.get('E20_ESCALATE_ALL') == '1' else '')
A = np.load(f'{D}/cheap.npz'); B = np.load(f'{D}/llm_s{seed}.npz')
t0 = time.perf_counter()
y = A['pred'].astype(int).copy(); p = A['prob'].astype(float).copy()
fl = safety_floor(c, seed); take = B['conf'] >= fl
y[B['idx'][take]] = B['pred'][take]; p[B['idx'][take]] = B['conf'][take]
t_merge = time.perf_counter() - t0
ids = [tuple(r) for r in A['ids']]; yl = y.tolist()
t0 = time.perf_counter(); consistency.solve(yl, p.tolist(), ids, method=METHOD, same_as_inside_rule=True); t_cons = time.perf_counter() - t0
P, R, F = prf1(yl, A['y'].tolist())
st = {'city': c, 'K': K, 'seed': seed, 'method': METHOD, 'safety_floor': fl, 'llm_labels_used': int(take.sum()),
      'merge_s': t_merge, 'consistency_s': t_cons, 'P': 100 * P, 'R': 100 * R, 'F1': 100 * F}
json.dump(st, open(f'{D}/stage_c_s{seed}.json', 'w'), indent=1)
a = json.load(open(f'{D}/stage_a.json')); b = json.load(open(f'{D}/stage_b_s{seed}.json'))
stages = {'featurize': a['featurize_s'], 'cheap_tier': a['cheap_s'], 'ltt': a['ltt_s'], 'routing': a['route_s'],
          'llm': b['llm_s'], 'merge': t_merge, 'consistency': t_cons}
summ = {'city': c, 'K': K, 'seed': seed, 'pairs': a['pairs'], 'workers': a['workers'], 'n_escalated': a['n_escalated'],
        'stages_s': stages, 'total_s': sum(stages.values()), 'pairs_per_s': a['pairs'] / sum(stages.values()),
        'model_load_s': b['model_load_s'], 'F1': st['F1'], 'P': st['P'], 'R': st['R']}
json.dump(summ, open(f'{D}/summary_s{seed}.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))

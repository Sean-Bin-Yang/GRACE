"""'Escalate everything' baseline over the three main LoRA seeds (0-2): the
fine-tuned agent predicts every test pair (phase_b_agent_fullset_ms_{city}_s{seed}.json,
from eval_agent_fullset.py), followed by the exact consistency solve without
the symbolic rule -- the same post-processing as the single-run numbers
previously reported from phase_b_agent_fullset_{city}.json.

Usage: python escalate_all_multiseed.py
"""
import os, sys, json, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consistency
from cascade_metrics import prf1

BASE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [0, 1, 2]

print(f"{'city':5s} {'P':>12s} {'R':>12s} {'F1':>12s}   per-seed F1")
for city in ['sin', 'tor', 'sea', 'mel']:
    rows = []
    for s in SEEDS:
        d = json.load(open(f'{BASE}/phase_b_agent_fullset_ms_{city}_s{s}.json'))['predictions']
        y_true = [r['true_label'] for r in d]
        y = [r['agent_pred'] for r in d]
        consistency.solve(y, [r['agent_confidence'] for r in d], [(r['id_h'], r['id_t']) for r in d])
        rows.append([v * 100 for v in prf1(y, y_true)])
    cols = list(zip(*rows))
    fmt = lambda c: f"{st.mean(c):6.2f}±{st.stdev(c):4.2f}"
    print(f"{city:5s} {fmt(cols[0]):>12s} {fmt(cols[1]):>12s} {fmt(cols[2]):>12s}   "
          + ' '.join(f'{f:.2f}' for f in cols[2]))

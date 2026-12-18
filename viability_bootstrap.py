"""Bootstrap 95% intervals for the viability-gate statistic Delta_val
(LLM-tier accuracy after the safety floor minus cheap-tier accuracy, on the
target validation pairs the calibrated gate escalates). Seeds 0-2, cached
validation predictions only. Analysis only -- the deployed gate is unchanged.

Usage: python viability_bootstrap.py
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from naive_gate_routing import BASE, SEEDS, safety_floor

B, rng = 10000, np.random.default_rng(0)
print(f"{'city':5s} {'n':>5s}  per-seed Delta_val [95% bootstrap CI] (pp)")
for city in ['sin', 'tor', 'sea', 'mel']:
    cells = []
    for s in SEEDS:
        f = f'{BASE}/phase_c_valid_agent_{city}.json' if s == 0 else f'{BASE}/phase_c_valid_agent_{city}_s{s}.json'
        rows, fl = json.load(open(f))['predictions'], safety_floor(city, s)
        diff = np.array([int((r['agent_pred'] if r['agent_confidence'] >= fl else r['cheap_pred']) == r['true_label'])
                         - int(r['cheap_pred'] == r['true_label']) for r in rows])
        boots = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1) * 100
        lo, hi = np.percentile(boots, [2.5, 97.5])
        cells.append(f"{diff.mean()*100:+6.2f} [{lo:+6.2f},{hi:+6.2f}]")
    print(f"{city:5s} {len(rows):5d}  " + '  '.join(cells))

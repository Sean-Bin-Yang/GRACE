"""Bonferroni (deployed) vs. fixed-sequence Learn-Then-Test for the cheap-tier
gate. Appendix analysis only -- the deployed gate is unchanged.

Fixed-sequence: thresholds on a predefined descending grid (0.995 -> 0.5,
step 0.001) are tested at the full level delta; stop at the first threshold
that cannot be certified. Coverage/risk on the test split, plus end-to-end F1
(calibrated cascade + symbolic rule, seeds 0-2, no viability gate), all from
cached predictions. The fixed-sequence gate accepts a superset of the
Bonferroni gate, so every escalated pair already has a cached agent prediction.

Usage: python fixed_sequence_ltt.py
"""
import os, sys, json, statistics as st
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibration
from naive_gate_routing import BASE, SEEDS, run, safety_floor

TARGET_RISK, DELTA = 0.05, 0.1
GRID = np.round(np.arange(0.995, 0.5, -0.001), 3)


def fixed_sequence_threshold(conf, correct, grid=GRID):
    conf, correct = np.asarray(conf), np.asarray(correct)
    best = float('inf')
    for t in grid:
        acc = conf >= t
        k = int((1 - correct[acc]).sum())
        if calibration.clopper_pearson_upper(k, int(acc.sum()), DELTA) > TARGET_RISK:
            break
        best = t
    return best


def cov_risk(conf, pred, true, tau):
    acc = [i for i, c in enumerate(conf) if c >= tau]
    if not acc:
        return 0.0, float('nan')
    return len(acc) / len(conf) * 100, sum(pred[i] != true[i] for i in acc) / len(acc) * 100


print(f"\n{'city':5s} {'bonf cov':>8s} {'bonf risk':>9s} {'fst cov':>8s} {'fst risk':>8s} | "
      f"{'bonf F1':>7s} {'fst F1':>7s} {'delta':>6s}")
for city in ['sin', 'tor', 'sea', 'mel']:
    exp = json.load(open(f'{BASE}/phase_b_escalated_{city}.json'))
    val = json.load(open(f'{BASE}/phase_c_valid_preds_{city}.json'))
    tau_f = fixed_sequence_threshold(val['valid_probs'], val['valid_correct'])
    conf, pred, true = exp['test_probs_cheap'], exp['test_pred_cheap'], exp['test_true']
    bc, br = cov_risk(conf, pred, true, exp['tau'])
    fc, fr = cov_risk(conf, pred, true, tau_f)
    acc_f = [c >= tau_f for c in conf]
    f_b = st.mean(run(exp, json.load(open(f'{BASE}/phase_b_agent_ms_{city}_s{s}.json')),
                      exp['accepted'], safety_floor(city, s), True) for s in SEEDS)
    f_f = st.mean(run(exp, json.load(open(f'{BASE}/phase_b_agent_ms_{city}_s{s}.json')),
                      acc_f, safety_floor(city, s), True) for s in SEEDS)
    print(f"{city:5s} {bc:7.1f}% {br:8.2f}% {fc:7.1f}% {fr:7.2f}% | {f_b:7.2f} {f_f:7.2f} {f_f - f_b:+6.2f}")

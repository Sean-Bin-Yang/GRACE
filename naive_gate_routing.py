"""End-to-end routing comparison: naive empirical-risk gate vs. the LTT gate.


Usage: python naive_gate_routing.py
"""
import os, sys, json, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consistency
from cascade_metrics import prf1

REPO = os.path.dirname(os.path.abspath(__file__))
# cached predictions (override with GRACE_CACHE, e.g. GRACE_CACHE=$REPO for regenerated files)
BASE = os.environ.get('GRACE_CACHE', os.path.join(REPO, 'cached_predictions'))
TARGET_RISK = 0.05
SEEDS = [0, 1, 2]


def naive_threshold(confidences, correct, target_risk):
    # identical to naive_calibration_baseline.naive_threshold (that module runs
    # its report at import time, so the function is duplicated here)
    order = sorted(range(len(confidences)), key=lambda i: -confidences[i])
    n_err, best_tau, best_m = 0, float('inf'), 0
    for rank, i in enumerate(order, 1):
        n_err += 1 - correct[i]
        if n_err / rank <= target_risk and rank > best_m:
            best_tau, best_m = confidences[i], rank
    return best_tau


def safety_floor(city, seed):
    for d in (BASE, os.path.join(REPO, 'adapters')):
        p = f'{d}/phase_b_lora_adapter_7b_ms_heldout_{city}_seed{seed}_safety_floor.json'
        if os.path.exists(p):
            return json.load(open(p))['tau']
    raise FileNotFoundError(p)


def run(exp, agent, accepted, tau_floor, rule):
    y_cheap, p_cheap = exp['test_pred_cheap'], exp['test_probs_cheap']
    pred = {p['idx']: p['agent_pred'] for p in agent['predictions']}
    conf = {p['idx']: p.get('agent_confidence', 0.5) for p in agent['predictions']}
    y, probs = [], []
    for i in range(exp['n_total']):
        if accepted[i]:
            y.append(y_cheap[i]); probs.append(p_cheap[i])
        else:
            y.append(pred[i] if conf[i] >= tau_floor else y_cheap[i]); probs.append(conf[i])
    consistency.solve(y, probs, exp['ids'], same_as_inside_rule=rule)
    return prf1(y, exp['test_true'])[2] * 100


if __name__ == '__main__':
    print(f"{'city':5s} {'LTT cov':>8s} {'naive cov':>9s} | {'LTT':>6s} {'naive':>6s} | {'LTT+rule':>8s} {'naive+rule':>10s}")
    for city in ['sin', 'tor', 'sea', 'mel']:
        exp = json.load(open(f'{BASE}/phase_b_escalated_{city}.json'))
        val = json.load(open(f'{BASE}/phase_c_valid_preds_{city}.json'))
        tau_n = naive_threshold(val['valid_probs'], val['valid_correct'], TARGET_RISK)
        acc_ltt = exp['accepted']
        acc_naive = [c >= tau_n for c in exp['test_probs_cheap']]
        assert all(a <= b for a, b in zip(acc_ltt, acc_naive)), 'naive gate must accept a superset of LTT'
        res = {k: [] for k in ('ltt', 'naive', 'ltt_r', 'naive_r')}
        for s in SEEDS:
            agent = json.load(open(f'{BASE}/phase_b_agent_ms_{city}_s{s}.json'))
            fl = safety_floor(city, s)
            res['ltt'].append(run(exp, agent, acc_ltt, fl, False))
            res['naive'].append(run(exp, agent, acc_naive, fl, False))
            res['ltt_r'].append(run(exp, agent, acc_ltt, fl, True))
            res['naive_r'].append(run(exp, agent, acc_naive, fl, True))
        m = {k: st.mean(v) for k, v in res.items()}
        print(f"{city:5s} {sum(acc_ltt)/len(acc_ltt)*100:7.1f}% {sum(acc_naive)/len(acc_naive)*100:8.1f}% | "
              f"{m['ltt']:6.2f} {m['naive']:6.2f} | {m['ltt_r']:8.2f} {m['naive_r']:10.2f}")

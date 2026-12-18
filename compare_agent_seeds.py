import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
import statistics
import sys

import consistency

BASE = os.path.dirname(os.path.abspath(__file__))


def load(city, seed):
    with open(f'{BASE}/phase_b_escalated_{city}.json') as f:
        exp = json.load(f)
    with open(f'{BASE}/phase_b_agent_ms_{city}_s{seed}.json') as f:
        agent = json.load(f)
    with open(f'{BASE}/phase_b_lora_adapter_7b_ms_heldout_{city}_seed{seed}_safety_floor.json') as f:
        floor = json.load(f)
    return exp, agent, floor['tau']


def prf1(y_pred, y_true):
    tot_p = true_p = pred_p = 0
    for i in range(len(y_pred)):
        if y_true[i] > 0:
            tot_p += 1
            if y_pred[i] == y_true[i]:
                true_p += 1
        if y_pred[i] > 0:
            pred_p += 1
    prec = rec = f1 = 0.0
    if tot_p and pred_p:
        rec = true_p / tot_p
        prec = true_p / pred_p
        if rec > 0 or prec > 0:
            f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


results = {}
for city in ['sin', 'tor', 'sea', 'mel']:
    off_f1s, on_f1s, deltas, propagateds, precisions = [], [], [], [], []
    for seed in [0, 1, 2]:
        exp, agent, tau = load(city, seed)
        n = exp['n_total']
        y_true = exp['test_true']
        y_cheap = exp['test_pred_cheap']
        accepted = exp['accepted']
        ids = exp['ids']

        agent_pred_by_idx = {p['idx']: p['agent_pred'] for p in agent['predictions']}
        agent_conf_by_idx = {p['idx']: p.get('agent_confidence', 0.5) for p in agent['predictions']}

        def resolved_pred(i):
            if agent_conf_by_idx[i] >= tau:
                return agent_pred_by_idx[i]
            return y_cheap[i]

        y_cascade = [y_cheap[i] if accepted[i] else resolved_pred(i) for i in range(n)]
        y_probs_for_solve = [
            exp['test_probs_cheap'][i] if accepted[i] else agent_conf_by_idx.get(i, 0.5)
            for i in range(n)
        ]

        y_off = list(y_cascade)
        consistency.solve(y_off, list(y_probs_for_solve), ids, same_as_inside_rule=False)
        _, _, f1_off = prf1(y_off, y_true)

        y_on = list(y_cascade)
        diag = consistency.solve(y_on, list(y_probs_for_solve), ids, same_as_inside_rule=True)
        _, _, f1_on = prf1(y_on, y_true)

        changed = [i for i in range(n) if y_off[i] != y_on[i]]
        correct_after = sum(1 for i in changed if y_on[i] == y_true[i])
        prec_changes = correct_after / len(changed) if changed else float('nan')

        off_f1s.append(f1_off * 100)
        on_f1s.append(f1_on * 100)
        deltas.append((f1_on - f1_off) * 100)
        propagateds.append(diag['same_as_inside_rule_propagated'])
        precisions.append(prec_changes * 100)

    results[city] = {
        'off_mean': statistics.mean(off_f1s), 'off_std': statistics.pstdev(off_f1s),
        'on_mean': statistics.mean(on_f1s), 'on_std': statistics.pstdev(on_f1s),
        'delta_mean': statistics.mean(deltas), 'delta_std': statistics.pstdev(deltas),
        'off_per_seed': off_f1s, 'on_per_seed': on_f1s,
        'propagated_per_seed': propagateds, 'precision_per_seed': precisions,
    }

print(f"{'city':6s} {'F1 off (mean±std)':>20s} {'F1 on (mean±std)':>20s} {'delta (mean±std)':>19s} {'propagated (per seed)':>24s} {'change precision':>18s}")
for city, r in results.items():
    print(f"{city:6s} {r['off_mean']:8.2f}±{r['off_std']:<5.2f}      "
          f"{r['on_mean']:8.2f}±{r['on_std']:<5.2f}      "
          f"{r['delta_mean']:+7.2f}±{r['delta_std']:<5.2f}    "
          f"{str(r['propagated_per_seed']):>17s}    "
          f"{min(r['precision_per_seed']):.1f}-{max(r['precision_per_seed']):.1f}%")

with open('results/same_as_inside_rule_multiseed_results.json', 'w') as f:
    json.dump(results, f, indent=2)

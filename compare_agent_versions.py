import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
import sys

import consistency


def load(city):
    base = os.path.dirname(os.path.abspath(__file__))
    with open(f'{base}/phase_b_escalated_{city}.json') as f:
        exp = json.load(f)
    with open(f'{base}/phase_b_agent_v7_{city}.json') as f:
        agent = json.load(f)
    with open(f'{base}/phase_b_lora_adapter_7b_v7_heldout_{city}_safety_floor.json') as f:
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


print(f"{'city':6s} {'F1 (rule off)':>14s} {'F1 (rule on)':>13s} {'delta':>8s} {'propagated':>11s} {'precision of changes':>22s}")
for city in ['sin', 'tor', 'sea', 'mel']:
    exp, agent, tau = load(city)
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
    precision_of_changes = correct_after / len(changed) if changed else float('nan')

    print(f"{city:6s} {f1_off*100:14.2f} {f1_on*100:13.2f} {(f1_on-f1_off)*100:+8.2f} "
          f"{diag['same_as_inside_rule_propagated']:11d} {precision_of_changes*100:21.1f}%")

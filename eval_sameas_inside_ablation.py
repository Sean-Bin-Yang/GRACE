"""Ablation: does the SAME_AS->INSIDE propagation rule (consistency.py's
propagate_same_as_inside, gated behind solve(..., same_as_inside_rule=True))
improve Melbourne's end-to-end cascade F1 when applied to the *system's own*
predictions (not oracle ground truth, unlike the earlier feasibility check)?

Reuses the exact same data combine_phase_b.py uses, with the same safety
floor, so the "rule off" row here should exactly reproduce the previously
reported v7_combine_withfloor_mel.log number (F1=67.68).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
import sys

import consistency

CITY = 'mel'
SAFETY_FLOOR = 0.8280860185623169

with open(f'phase_b_escalated_{CITY}.json') as f:
    exp = json.load(f)
with open(f'phase_b_agent_v7_{CITY}.json') as f:
    agent = json.load(f)

n = exp['n_total']
y_true = exp['test_true']
y_cheap = exp['test_pred_cheap']
accepted = exp['accepted']
ids = exp['ids']

agent_pred_by_idx = {p['idx']: p['agent_pred'] for p in agent['predictions']}
agent_conf_by_idx = {p['idx']: p.get('agent_confidence', 0.5) for p in agent['predictions']}


def resolved_pred(i):
    if agent_conf_by_idx[i] >= SAFETY_FLOOR:
        return agent_pred_by_idx[i]
    return y_cheap[i]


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


y_cascade = [y_cheap[i] if accepted[i] else resolved_pred(i) for i in range(n)]
y_probs_for_solve = [
    exp['test_probs_cheap'][i] if accepted[i] else agent_conf_by_idx.get(i, 0.5)
    for i in range(n)
]

print(f'=== Melbourne, same_as_inside_rule ablation (safety_floor={SAFETY_FLOOR}) ===\n')

for rule_on in (False, True):
    y_pred = list(y_cascade)
    y_probs = list(y_probs_for_solve)
    diag = consistency.solve(y_pred, y_probs, ids, same_as_inside_rule=rule_on)
    p, r, f1 = prf1(y_pred, y_true)
    label = 'rule ON ' if rule_on else 'rule OFF'
    print(f'{label}  P={p*100:6.2f}  R={r*100:6.2f}  F1={f1*100:6.2f}  '
          f"propagated={diag['same_as_inside_rule_propagated']}")

# breakdown: of the pairs the rule retargeted, how many were actually correct?
y_pred_off = list(y_cascade)
consistency.solve(y_pred_off, list(y_probs_for_solve), ids, same_as_inside_rule=False)

y_pred_on = list(y_cascade)
consistency.solve(y_pred_on, list(y_probs_for_solve), ids, same_as_inside_rule=True)

inside = 2  # config.relationships['INSIDE']
changed = [i for i in range(n) if y_pred_off[i] != y_pred_on[i]]
correct_after = sum(1 for i in changed if y_pred_on[i] == y_true[i])
was_correct_before = sum(1 for i in changed if y_pred_off[i] == y_true[i])
print(f'\n{len(changed)} predictions changed by the rule.')
print(f'  correct AFTER the rule fired: {correct_after}/{len(changed)} ({100*correct_after/max(len(changed),1):.1f}%)')
print(f'  were already correct BEFORE (rule made them wrong): {was_correct_before}/{len(changed)}')

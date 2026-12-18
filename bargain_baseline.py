"""BARGAIN-style calibration baseline vs. our Learn-Then-Test.

"""
import json
import math
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
TARGET_RISK = 0.05
DELTA = 0.1
T = 1 - TARGET_RISK  # BARGAIN's accuracy target, matched to our target_risk


def empirical_bernstein_lcb(samples, delta):
    """Maurer & Pontil (COLT 2009) one-sided lower confidence bound on the
    mean of n iid [0,1] samples, valid w.p. >= 1-delta."""
    n = len(samples)
    if n < 2:
        return 0.0
    mean = sum(samples) / n
    var = sum((s - mean) ** 2 for s in samples) / (n - 1)  # sample variance
    lcb = mean - math.sqrt(2 * var * math.log(2 / delta) / n) - 7 * math.log(2 / delta) / (3 * (n - 1))
    return lcb


def bargain_style_threshold(cheap_conf, cheap_pred, agent_pred, y_true, T, delta):
    """Descending-threshold search: find the LARGEST accepted set (over all
    candidate prefixes of cheap-confidence-descending order, not just the
    first one checked) such that the empirical-Bernstein LCB on
    P(cheap_pred==agent_pred) >= T at 1-delta. Does not stop at the first
    failing prefix: the correction term shrinks as n grows (both the
    variance term ~1/sqrt(n) and the constant term ~1/n), so a small-n
    prefix can fail while a larger one passes -- the same non-monotonicity
    that Learn-Then-Test's own search (calibration.py) already accounts for
    by checking every candidate m, not breaking early."""
    order = sorted(range(len(cheap_conf)), key=lambda i: -cheap_conf[i])
    agree = [1.0 if cheap_pred[i] == agent_pred[i] else 0.0 for i in range(len(cheap_conf))]
    agree_sorted = [agree[i] for i in order]

    best_rho = None
    best_n = 0
    check_points = sorted(set(list(range(50, len(order), 25)) + [len(order) - 1]))
    for k in check_points:
        n = k + 1
        lcb = empirical_bernstein_lcb(agree_sorted[:n], delta)
        if lcb >= T and n > best_n:
            best_n = n
            best_rho = cheap_conf[order[k]]
    return best_rho, best_n, order


def prf1_binary_accept(y_true, y_pred_if_accept, accepted_mask, fallback_pred):
    """precision/recall/F1 treating >0 relation as positive, using
    agent-tier prediction where accepted, cheap-tier fallback otherwise."""
    y_pred = [y_pred_if_accept[i] if accepted_mask[i] else fallback_pred[i] for i in range(len(y_true))]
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


print(f"{'city':6s} {'LTT coverage':>13s} {'LTT true-risk':>14s} {'BARGAIN coverage':>17s} "
      f"{'BARGAIN oracle-agree':>21s} {'BARGAIN TRUE accuracy on accepted':>35s}")

for city in ['sin', 'tor', 'sea']:
    with open(f'{BASE}/phase_b_escalated_{city}.json') as f:
        exp = json.load(f)
    with open(f'{BASE}/phase_b_agent_fullset_{city}.json') as f:
        full_agent = json.load(f)

    y_true = exp['test_true']
    cheap_pred = exp['test_pred_cheap']
    cheap_conf = exp['test_probs_cheap']
    ltt_accepted = exp['accepted']
    ltt_tau = exp['tau']

    n = exp['n_total']
    agent_pred_by_idx = {p['idx']: p['agent_pred'] for p in full_agent['predictions']}
    # map agent's string/letter relation back to int code consistent with cheap_pred's encoding
    # (cheap_pred is already int-coded 0-3; agent_pred from eval script is the same LETTER_TO_RELATION int mapping)
    agent_pred_int = {i: agent_pred_by_idx[i] for i in range(n)}
    agent_pred_list = [agent_pred_int[i] for i in range(n)]

    # LTT's own empirical true-label risk on its accepted set
    ltt_correct = [1 for i in range(n) if ltt_accepted[i] and cheap_pred[i] == y_true[i]]
    ltt_n_accepted = sum(ltt_accepted)
    ltt_true_risk = 1 - (len(ltt_correct) / ltt_n_accepted) if ltt_n_accepted else float('nan')

    rho, n_bargain_accept, order = bargain_style_threshold(cheap_conf, cheap_pred, agent_pred_list, y_true, T, DELTA)
    bargain_accepted = set(order[:n_bargain_accept])

    agree_count = sum(1 for i in bargain_accepted if cheap_pred[i] == agent_pred_list[i])
    oracle_agreement = agree_count / n_bargain_accept if n_bargain_accept else float('nan')

    true_correct = sum(1 for i in bargain_accepted if cheap_pred[i] == y_true[i])
    true_acc = true_correct / n_bargain_accept if n_bargain_accept else float('nan')

    print(f"{city:6s} {ltt_n_accepted/n*100:12.1f}% {ltt_true_risk*100:13.2f}% "
          f"{n_bargain_accept/n*100:16.1f}% {oracle_agreement*100:20.2f}% {true_acc*100:34.2f}%")

results = {}
for city in ['sin', 'tor', 'sea']:
    pass
print("\n(LTT true-risk is empirical error rate on LTT's own accepted set, should be <= target_risk=5% by "
      "construction of the Learn-Then-Test guarantee; BARGAIN's 'oracle-agree' column is the metric IT actually "
      "guarantees >=T=95%; 'TRUE accuracy on accepted' is what matters for our task and is NOT what BARGAIN's "
      "guarantee is about -- the gap between the two BARGAIN columns is the point.)")

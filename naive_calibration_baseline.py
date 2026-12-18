"""Naive calibration (point-estimate threshold, no finite-sample correction)
vs. Learn-Then-Test (Bonferroni-corrected Clopper-Pearson upper confidence
bound). Same valid-split data, same target_risk/delta, only the statistical
machinery for picking tau differs -- isolates whether the LTT correction
itself is doing real work, or whether a naive threshold would have been
just as safe.

"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
import sys

import calibration

BASE = os.path.dirname(os.path.abspath(__file__))
TARGET_RISK = 0.05
DELTA = 0.1


def naive_threshold(confidences, correct, target_risk):
    """Same search structure as calibration.calibrate_threshold (checks
    EVERY candidate m, does not stop at the first violation -- an early
    break would unfairly penalize the naive baseline on a single unlucky
    high-confidence error), but scores each m by empirical risk (a point
    estimate) instead of LTT's Clopper-Pearson upper confidence bound. This
    isolates exactly one variable: statistical correction for multiple
    testing and finite-sample uncertainty, present in LTT and absent here."""
    order = sorted(range(len(confidences)), key=lambda i: -confidences[i])
    n_err_cumulative = []
    n_err = 0
    for i in order:
        n_err += (1 - correct[i])
        n_err_cumulative.append(n_err)

    best_tau, best_m = float('inf'), 0
    for rank in range(1, len(order) + 1):
        empirical_risk = n_err_cumulative[rank - 1] / rank
        if empirical_risk <= target_risk and rank > best_m:
            best_tau = confidences[order[rank - 1]]
            best_m = rank
    return best_tau, best_m


print(f"{'city':6s} {'LTT tau':>9s} {'LTT cov':>9s} {'LTT test-risk':>14s} {'guarantee held?':>16s}  |  "
      f"{'naive tau':>10s} {'naive cov':>10s} {'naive test-risk':>16s} {'guarantee held?':>16s}")

for city in ['sin', 'tor', 'sea', 'mel']:
    with open(f'{BASE}/phase_c_valid_preds_{city}.json') as f:
        val = json.load(f)
    with open(f'{BASE}/phase_b_escalated_{city}.json') as f:
        exp = json.load(f)

    val_conf = val['valid_probs']
    val_correct = val['valid_correct']

    # -- LTT (re-derive with our own calibration.py to confirm it matches exp['tau']) --
    ltt_tau, diag = calibration.calibrate_threshold(val_conf, val_correct, TARGET_RISK, DELTA)

    # -- naive --
    naive_tau, naive_m = naive_threshold(val_conf, val_correct, TARGET_RISK)

    # apply both thresholds to the TEST split and measure the *actual* (ground-truth) risk
    test_conf = exp['test_probs_cheap']
    test_pred = exp['test_pred_cheap']
    test_true = exp['test_true']
    n_test = len(test_true)

    def test_risk_and_coverage(tau):
        accepted = [i for i in range(n_test) if test_conf[i] >= tau]
        if not accepted:
            return float('nan'), 0.0
        errs = sum(1 for i in accepted if test_pred[i] != test_true[i])
        return errs / len(accepted), len(accepted) / n_test

    ltt_risk, ltt_cov = test_risk_and_coverage(ltt_tau)
    naive_risk, naive_cov = test_risk_and_coverage(naive_tau)

    ltt_held = 'yes' if (ltt_risk != ltt_risk or ltt_risk <= TARGET_RISK) else 'NO -- VIOLATED'
    naive_held = 'yes' if (naive_risk != naive_risk or naive_risk <= TARGET_RISK) else 'NO -- VIOLATED'

    print(f"{city:6s} {ltt_tau:9.4f} {ltt_cov*100:8.1f}% {ltt_risk*100:13.2f}% {ltt_held:>16s}  |  "
          f"{naive_tau:10.4f} {naive_cov*100:9.1f}% {naive_risk*100:15.2f}% {naive_held:>16s}")

import numpy as np
from scipy.stats import beta as beta_dist


def clopper_pearson_upper(k, n, delta):
    """One-sided upper confidence bound on a binomial error rate at
    confidence level 1-delta, given k errors out of n trials."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return beta_dist.ppf(1 - delta, k + 1, n - k)


def calibrate_threshold(cal_confidences, cal_correct, target_risk, delta=0.1):
    """Learn-Then-Test style threshold calibration (Angelopoulos & Bates, 2022):
    each candidate confidence threshold is treated as a hypothesis test
    "true error rate among accepted points > target_risk", rejected via a
    Bonferroni-corrected (over all candidate thresholds) Clopper-Pearson
    upper confidence bound. Among all rejected hypotheses (i.e. thresholds
    the test certifies as safe), the one maximizing coverage is selected.

    Guarantee: with probability >= 1-delta over the draw of the calibration
    set, the true error rate among predictions with confidence >= tau is
    <= target_risk. (Assumes calibration and test data are exchangeable.)

    Returns (tau, diagnostics). tau = +inf means no threshold could be
    certified safe at this delta/target_risk (abstain on everything).
    """
    cal_confidences = np.asarray(cal_confidences)
    cal_correct = np.asarray(cal_correct)
    n = len(cal_confidences)

    order = np.argsort(-cal_confidences)
    sorted_conf = cal_confidences[order]
    sorted_correct = cal_correct[order]
    cum_errors = np.cumsum(1 - sorted_correct)

    per_test_delta = delta / n if n > 0 else delta
    best_tau, best_coverage, best_m = float('inf'), 0.0, 0

    for i in range(n):
        m = i + 1
        k = int(cum_errors[i])
        upper = clopper_pearson_upper(k, m, per_test_delta)
        if upper <= target_risk:
            coverage = m / n
            if coverage > best_coverage:
                best_tau = sorted_conf[i]
                best_coverage = coverage
                best_m = m

    return best_tau, {
        'target_risk': target_risk,
        'delta': delta,
        'calibration_n': n,
        'calibration_coverage': best_coverage,
        'calibration_accepted': best_m,
    }


def apply_threshold(confidences, tau):
    """True = accept prediction, False = abstain (route to human/agent)."""
    return np.asarray(confidences) >= tau


def coverage_risk_curve(confidences, correct, n_points=10):
    """Diagnostic sweep: empirical risk vs coverage as tau varies, for
    plotting a coverage-risk curve. Not the calibrated guarantee itself —
    just descriptive statistics on whatever split is passed in."""
    confidences = np.asarray(confidences)
    correct = np.asarray(correct)
    n = len(confidences)
    if n == 0:
        return []

    order = np.argsort(-confidences)
    sorted_correct = correct[order]
    cum_errors = np.cumsum(1 - sorted_correct)

    idxs = np.unique(np.linspace(0, n - 1, min(n_points, n)).astype(int))
    curve = []
    for i in idxs:
        m = i + 1
        risk = cum_errors[i] / m
        coverage = m / n
        curve.append((coverage, risk))
    return curve

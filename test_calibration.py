import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from calibration import clopper_pearson_upper, calibrate_threshold, apply_threshold, coverage_risk_curve


def test_clopper_pearson_edge_cases():
    assert clopper_pearson_upper(0, 0, 0.1) == 1.0
    assert clopper_pearson_upper(10, 10, 0.1) == 1.0
    upper = clopper_pearson_upper(0, 100, 0.1)
    assert 0.0 < upper < 0.1, f'expected a small but nonzero upper bound, got {upper}'
    print('PASS: clopper_pearson_edge_cases')


def test_calibrate_threshold_perfect_classifier():
    rng = np.random.RandomState(0)
    n = 500
    confidences = rng.uniform(0.5, 1.0, n)
    correct = np.ones(n, dtype=int)

    tau, diag = calibrate_threshold(confidences, correct, target_risk=0.05, delta=0.1)

    assert diag['calibration_coverage'] == 1.0, 'a classifier that is never wrong should accept everything'
    assert tau <= confidences.min() + 1e-9
    print('PASS: calibrate_threshold_perfect_classifier')


def test_calibrate_threshold_always_wrong():
    rng = np.random.RandomState(0)
    n = 500
    confidences = rng.uniform(0.5, 1.0, n)
    correct = np.zeros(n, dtype=int)

    tau, diag = calibrate_threshold(confidences, correct, target_risk=0.05, delta=0.1)

    assert diag['calibration_coverage'] == 0.0, 'a classifier that is always wrong should accept nothing at 5% target risk'
    assert tau == float('inf')
    print('PASS: calibrate_threshold_always_wrong')


def test_calibrate_threshold_stricter_risk_means_less_or_equal_coverage():
    # confidence perfectly (monotonically) correlated with correctness:
    # higher confidence => more likely correct.
    rng = np.random.RandomState(1)
    n = 2000
    confidences = rng.uniform(0, 1, n)
    prob_correct = confidences  # higher confidence -> higher chance of being correct
    correct = (rng.uniform(0, 1, n) < prob_correct).astype(int)

    tau_loose, diag_loose = calibrate_threshold(confidences, correct, target_risk=0.30, delta=0.1)
    tau_strict, diag_strict = calibrate_threshold(confidences, correct, target_risk=0.05, delta=0.1)

    assert diag_strict['calibration_coverage'] <= diag_loose['calibration_coverage'], \
        'a stricter risk target should not accept a larger fraction of examples'
    print('PASS: calibrate_threshold_stricter_risk_means_less_or_equal_coverage '
          f"(loose={diag_loose['calibration_coverage']:.3f}, strict={diag_strict['calibration_coverage']:.3f})")


def test_guarantee_holds_on_held_out_split():
    # calibrate on one synthetic split, verify empirical risk on an
    # independent split drawn from the same distribution respects the bound
    # (checked probabilistically: should hold in the overwhelming majority
    # of repeated trials given delta=0.1).
    rng = np.random.RandomState(42)
    target_risk = 0.1
    delta = 0.1
    violations = 0
    trials = 30

    for t in range(trials):
        n = 1000
        conf_cal = rng.uniform(0, 1, n)
        correct_cal = (rng.uniform(0, 1, n) < conf_cal).astype(int)
        tau, _ = calibrate_threshold(conf_cal, correct_cal, target_risk, delta)

        conf_test = rng.uniform(0, 1, n)
        correct_test = (rng.uniform(0, 1, n) < conf_test).astype(int)
        accepted = apply_threshold(conf_test, tau)
        if accepted.sum() > 0:
            risk = (1 - correct_test[accepted]).mean()
            if risk > target_risk:
                violations += 1

    # with delta=0.1 we expect the guarantee to hold in >=90% of trials on
    # average; assert it's not wildly broken (allow some slack for n=30 trials).
    assert violations <= trials * 0.3, f'{violations}/{trials} trials violated the risk bound — too many'
    print(f'PASS: guarantee_holds_on_held_out_split ({violations}/{trials} violations, delta=0.1)')


def test_apply_threshold_and_curve_shapes():
    confidences = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    correct = np.array([1, 1, 0, 1, 0])

    accepted = apply_threshold(confidences, 0.7)
    assert list(accepted) == [True, True, True, False, False]

    curve = coverage_risk_curve(confidences, correct, n_points=5)
    assert len(curve) == 5
    coverages = [c for c, _ in curve]
    assert coverages == sorted(coverages), 'coverage should increase monotonically as threshold sweeps down'
    print('PASS: apply_threshold_and_curve_shapes')


if __name__ == '__main__':
    test_clopper_pearson_edge_cases()
    test_calibrate_threshold_perfect_classifier()
    test_calibrate_threshold_always_wrong()
    test_calibrate_threshold_stricter_risk_means_less_or_equal_coverage()
    test_guarantee_holds_on_held_out_split()
    test_apply_threshold_and_curve_shapes()
    print('\nAll calibration.py tests passed.')

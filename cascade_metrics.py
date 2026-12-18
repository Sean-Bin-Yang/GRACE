"""Shared scoring for GRACE's KG-completion cascade. Extracted from
combine_phase_b.py (previously a local function, and duplicated ad hoc in
exploratory scripts) so combine_phase_b.py and run_relation_gate_sweep.py
share one implementation.
"""


def prf1(y_pred, y_true):
    """Positive class = any relation id > 0 (i.e. anything but
    NO_RELATIONSHIP). A predicted positive only counts as a true positive
    if it exactly matches y_true (not merely 'both non-zero').

    Returns (precision, recall, f1) as fractions in [0, 1].
    """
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

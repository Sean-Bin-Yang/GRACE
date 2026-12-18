"""Per-relation-type generalization of the cascade's global safety-floor
mechanism (calibrate_agent.py + combine_phase_b.py's --safety_floor).
"""
import config
import calibration

RELATION_NAMES = {v: k for k, v in config.relationships.items()}


def calibrate_relation_thresholds(valid_predictions, relations=None, target_risk=0.15, delta=0.1, min_n=5):
    """Calibrate an independent safety-floor tau per relation type, using
    only held-out valid-split data (never test data).

    valid_predictions: list of dicts matching a
        phase_c_valid_agent_<city>[_s{seed}].json's 'predictions' list --
        each needs 'agent_pred' (int), 'agent_confidence' (float in
        [0, 1]), 'true_label' (int). This must be a split never used to
        pick the deployed global tau (calibrate_agent.py uses a separate,
        training-time calibration split), to avoid double-dipping the
        same held-out data for two different thresholds.
    relations: iterable of relation ids to calibrate independently.
        Defaults to config.relationships.values() (all 4 types).
    target_risk, delta: passed through verbatim to
        calibration.calibrate_threshold per relation.
    min_n: relations with fewer than this many agent_pred==relation
        examples in valid_predictions are skipped entirely -- Learn-Then-
        Test's Bonferroni correction over n candidate thresholds is not
        statistically meaningful on tiny n. Default 5.

    Returns {relation_id: (tau, diagnostics)} -- only for relations with
    >= min_n examples. A relation id ABSENT from the returned dict means
    "not enough data to attempt calibration" -- callers must treat this
    as "fall back to the global floor," which is NOT the same thing as an
    entry with tau=float('inf') (a certified abstention on that relation).
    """
    if relations is None:
        relations = config.relationships.values()

    result = {}
    for rel in relations:
        rows = [p for p in valid_predictions if p['agent_pred'] == rel]
        if len(rows) < min_n:
            continue
        confs = [p['agent_confidence'] for p in rows]
        corrects = [int(p['true_label'] == rel) for p in rows]
        tau, diag = calibration.calibrate_threshold(confs, corrects, target_risk, delta)
        result[rel] = (tau, diag)
    return result


def should_deploy_relation_gate(valid_predictions, relation, tau, global_tau=float('-inf')):
    """Second-level, held-out check: does actually USING this relation's
    calibrated tau (accept agent if confidence>=tau, else fall back to the
    cheap tier's prediction) beat what would happen if we did NOT deploy
    it -- i.e. fell back to the existing global_tau for this relation
    instead -- on this relation's own valid-split predictions?

    Motivation: calibrate_relation_thresholds() only certifies that
    whatever IS accepted meets the target risk bound -- it says nothing
    about whether the resulting policy is actually better than the real
    alternative a caller would otherwise use. Concretely: for some (city,
    relation) cells (observed: Singapore/Toronto's SAME_AS and INSIDE)
    the agent is right far more often than the cheap tier is on that
    same relation's hard cases, so forcing a confidence-based fallback to
    cheap (e.g. tau=inf) actively hurts -- this function catches that
    using ONLY held-out data, before ever touching test.

    Comparison is against the ACTUAL fallback policy (global_tau applied
    to this same relation), not a "trust unconditionally" proxy -- the two
    are usually close (a deployed global floor is typically permissive
    enough to rarely reject anything) but can diverge, e.g. when a
    relation's own calibrated tau is *more permissive* than global_tau: in
    that case NOT deploying it means falling back to a *stricter* policy
    than the relation's own evidence supports, which can cost real
    accuracy even though nothing on the accept/reject margin looked wrong
    (observed: Seattle's INSIDE, tau=0.397 vs global_tau=0.798 -- a valid
    exact tie in accuracy against the old "trust unconditionally" proxy,
    but a real, avoidable loss on test once measured against the true
    global_tau fallback).

    On an exact tie in accuracy between the two policies, prefers
    deploying iff the relation's own tau is at least as permissive as
    global_tau (tau <= global_tau) -- deploying then cannot make the
    effective policy any stricter than the fallback would have been, so
    there is no downside to preferring it, and (per the Seattle/INSIDE
    case above) sometimes a real upside not visible in the tied valid-set
    accuracy alone.

    Returns True iff `relation` should be included in the per_relation_tau
    map passed to apply_relation_gate(); False means callers should
    exclude it and let apply_relation_gate fall back to global_tau there.
    """
    rows = [p for p in valid_predictions if p['agent_pred'] == relation]
    if not rows:
        return False

    def n_correct(threshold):
        return sum(
            1 for p in rows
            if (p['agent_confidence'] >= threshold and p['true_label'] == relation)
            or (p['agent_confidence'] < threshold and p['cheap_pred'] == p['true_label'])
        )

    gated_correct = n_correct(tau)
    fallback_correct = n_correct(global_tau)

    if gated_correct != fallback_correct:
        return gated_correct > fallback_correct
    return tau <= global_tau


def apply_relation_gate(escalated_predictions, per_relation_tau, global_tau, y_cheap, y_probs_cheap):
    """Resolve a full-length cascade prediction/probability array from an
    escalated (agent-tier) prediction set, using relation-specific safety
    floors where calibrated and the single global floor everywhere else --
    the generalization of combine_phase_b.py's resolved_pred()/
    --safety_floor logic to a per-relation map.

    escalated_predictions: list of dicts with 'idx' (int, index into
        y_cheap/y_probs_cheap), 'agent_pred' (int), 'agent_confidence'
        (float) -- the schema shared by phase_b_agent_<city>.json and
        phase_b_agent_ms_<city>_s{seed}.json's 'predictions' list.
    per_relation_tau: {relation_id: tau}. May be {} (always use
        global_tau, equivalent to today's --safety_floor-only behavior).
    global_tau: float. Pass float('-inf') to mean "always trust the
        agent" for any relation with no entry in per_relation_tau
        (equivalent to combine_phase_b.py's behavior when --safety_floor
        is omitted entirely).
    y_cheap, y_probs_cheap: full-length arrays, e.g.
        exp['test_pred_cheap'] / exp['test_probs_cheap'].

    Returns (y_pred, y_probs, diagnostics):
      y_pred, y_probs -- full-length lists, copies of
        y_cheap/y_probs_cheap with every escalated idx overwritten by
        either the agent's own (pred, confidence) [if accepted] or the
        cheap tier's own (pred, prob) at that same idx [if rejected] --
        kept CONSISTENTLY PAIRED (unlike combine_phase_b.py's existing
        y_probs_for_solve construction for the plain --safety_floor path,
        which always uses the agent's confidence even when the safety
        floor caused a fallback to the cheap tier's prediction -- a known
        pre-existing quirk this function intentionally does not
        replicate).
      diagnostics -- {'n_escalated', 'n_relation_gated', 'n_global_gated',
        'n_agent_accepted', 'n_cheap_fallback'}.

    Does not call consistency.resolve_inside_exact / consistency.solve --
    callers run that afterward on the returned (y_pred, y_probs), exactly
    as combine_phase_b.py already does.
    """
    y_pred = list(y_cheap)
    y_probs = list(y_probs_cheap)

    n_relation_gated = n_global_gated = n_agent_accepted = n_cheap_fallback = 0

    for p in escalated_predictions:
        i = p['idx']
        rel = p['agent_pred']
        conf = p['agent_confidence']

        if rel in per_relation_tau:
            tau = per_relation_tau[rel]
            n_relation_gated += 1
        else:
            tau = global_tau
            n_global_gated += 1

        if conf >= tau:
            y_pred[i] = rel
            y_probs[i] = conf
            n_agent_accepted += 1
        else:
            y_pred[i] = y_cheap[i]
            y_probs[i] = y_probs_cheap[i]
            n_cheap_fallback += 1

    diagnostics = {
        'n_escalated': len(escalated_predictions),
        'n_relation_gated': n_relation_gated,
        'n_global_gated': n_global_gated,
        'n_agent_accepted': n_agent_accepted,
        'n_cheap_fallback': n_cheap_fallback,
    }
    return y_pred, y_probs, diagnostics


def apply_structural_fallback(y_pred_before_solve, y_pred_after_solve, y_cheap):
    """A THIRD, structurally-independent candidate signal, distinct from
    confidence-based gating: consistency.resolve_inside_exact() drops any
    INSIDE prediction that loses a per-head confidence-weighted conflict
    (multi-parent or cycle), silently defaulting the loser to
    NO_RELATIONSHIP. That default is a reasonable guess but not
    necessarily the BEST one available -- the cheap tier's own prediction
    at that same index is a second opinion the solver never consults.

    This reassigns every index whose prediction changed due to the
    solver's conflict resolution (i.e. y_pred_before_solve[i] == INSIDE
    but y_pred_after_solve[i] != INSIDE) to the cheap tier's prediction
    instead of the solver's NO_RELATIONSHIP default. Deterministic,
    parameter-free -- no calibration, no threshold, so it carries none of
    the held-out-calibration caveats the confidence-based gates above do.
    Small effect in practice (only fires on the sparse subset of INSIDE
    predictions that lose a real structural conflict) but was found, on
    real cascade data, to be a genuinely independent signal from
    confidence -- it can help specifically in (city, relation) cells where
    confidence-based relation gating was vetoed by
    should_deploy_relation_gate (e.g. sin/tor's INSIDE).

    All three arrays must be the same length and index-aligned (e.g.
    y_pred_before_solve = the y_pred returned by apply_relation_gate,
    y_pred_after_solve = that same array after consistency.solve() has
    mutated it in place, y_cheap = the full-length cheap-tier prediction
    array). Returns a NEW list; does not mutate its inputs.
    """
    inside = config.relationships['INSIDE']
    y_pred = list(y_pred_after_solve)
    for i in range(len(y_pred)):
        if y_pred_before_solve[i] == inside and y_pred_after_solve[i] != inside:
            y_pred[i] = y_cheap[i]
    return y_pred

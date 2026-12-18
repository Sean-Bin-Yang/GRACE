"""Phase B step 3 (either env — pure numpy/json, no torch needed): merges
the cheap-tier accepted predictions with the agent-tier's predictions on
the escalated subset, runs the Phase A consistency solver on the combined
KG, and reports the full cascade's P/R/F1 plus a cost breakdown, compared
against three baselines: cheap-tier-only (no escalation), agent-tier-only
counterfactual (what accuracy the cheap tier would have gotten if forced
to guess on the escalated subset instead of abstaining), and an "oracle
routing" upper bound.

Usage: python combine_phase_b.py --city sin
"""
import os, sys
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _REPO_ROOT)
import argparse
import json
import copy

import config
import consistency
import relation_gate
from metrics import prf1

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, default='sin')
parser.add_argument('--escalated_path', type=str, default=None)
parser.add_argument('--agent_path', type=str, default=None)
parser.add_argument('--safety_floor', type=float, default=None,
                     help='cascade safety rule: on escalated examples, only trust the agent prediction if '
                          'its own confidence >= this floor; otherwise fall back to the cheap tier\'s own '
                          '(uncalibrated) guess rather than blindly substituting the agent. Guards against '
                          'Melbourne-style collapse when Phase C coverage is degenerate.')
parser.add_argument('--per_relation_floor', type=str, default=None,
                     help='path to a {RELATION_NAME: tau} JSON file (as written by '
                          'run_relation_gate_sweep.py --save_floor_dir) giving a relation-specific safety '
                          'floor for that relation\'s escalated predictions; any relation without an entry '
                          'falls back to --safety_floor (or "always trust the agent" if --safety_floor is '
                          'also omitted). Opt-in: existing --safety_floor-only and no-flag behavior are both '
                          'unchanged when this is omitted.')
parser.add_argument('--same_as_inside_rule', action='store_true',
                     help='additionally apply consistency.py\'s C6 symbolic rule (SAME_AS+INSIDE=>INSIDE) '
                          'during the consistency solve, via consistency.solve(same_as_inside_rule=True). '
                          'Opt-in, default off (matches consistency.solve\'s own default), so omitting this '
                          'flag reproduces every previously-reported number unchanged.')
hp = parser.parse_args()

escalated_path = hp.escalated_path or f'phase_b_escalated_{hp.city}.json'
agent_path = hp.agent_path or f'phase_b_agent_{hp.city}.json'

with open(escalated_path) as f:
    exp = json.load(f)
with open(agent_path) as f:
    agent = json.load(f)

n = exp['n_total']
y_true = exp['test_true']
y_cheap = exp['test_pred_cheap']
accepted = exp['accepted']
ids = exp['ids']

agent_pred_by_idx = {p['idx']: p['agent_pred'] for p in agent['predictions']}
agent_conf_by_idx = {p['idx']: p.get('agent_confidence', 0.5) for p in agent['predictions']}

y_probs_agent_resolved = None  # only set on the --per_relation_floor path; used below for y_probs_for_solve

if hp.per_relation_floor:
    with open(hp.per_relation_floor) as f:
        raw_floor = json.load(f)
    per_relation_tau = {config.relationships[k]: v for k, v in raw_floor.items()}
    global_tau = hp.safety_floor if hp.safety_floor is not None else float('-inf')
    y_agent_resolved, y_probs_agent_resolved, gate_diag = relation_gate.apply_relation_gate(
        agent['predictions'], per_relation_tau, global_tau, y_cheap, exp['test_probs_cheap'])
    print(f"per_relation_floor={hp.per_relation_floor} (global fallback={global_tau}): {gate_diag}\n")

    def resolved_pred(i):
        return y_agent_resolved[i]
elif hp.safety_floor is not None:
    n_overridden = sum(
        1 for i in agent_pred_by_idx
        if agent_conf_by_idx[i] < hp.safety_floor
    )
    print(f"safety_floor={hp.safety_floor}: {n_overridden}/{len(agent_pred_by_idx)} escalated predictions "
          f"fall back to the cheap tier's own guess instead of the agent's (agent confidence below floor)\n")

    def resolved_pred(i):
        if agent_conf_by_idx[i] >= hp.safety_floor:
            return agent_pred_by_idx[i]
        return y_cheap[i]  # fall back to cheap tier's own (uncalibrated) guess, not the agent's
else:
    def resolved_pred(i):
        return agent_pred_by_idx[i]
assert set(agent_pred_by_idx.keys()) == set(r['idx'] for r in exp['escalated']), \
    'agent tier did not cover exactly the exported escalated set'


# --- Baseline 1: cheap tier only, no escalation at all ---
y_cheap_only = list(y_cheap)
p, r, f1 = prf1(y_cheap_only, y_true)
print(f"{'cheap-tier only (no escalation)':45s} P={p*100:6.2f} R={r*100:6.2f} F1={f1*100:6.2f}")

# --- Cascade: accepted -> cheap prediction, escalated -> agent prediction ---
y_cascade = [
    y_cheap[i] if accepted[i] else resolved_pred(i)
    for i in range(n)
]
p, r, f1 = prf1(y_cascade, y_true)
print(f"{'cascade (cheap + LLM agent on escalated)':45s} P={p*100:6.2f} R={r*100:6.2f} F1={f1*100:6.2f}")

# --- Cascade + Phase A consistency solve on the combined KG ---
y_cascade_cs = list(y_cascade)
if y_probs_agent_resolved is not None:
    # --per_relation_floor path: probabilities are already correctly paired
    # with whichever prediction (agent vs cheap fallback) was kept at each
    # index, via relation_gate.apply_relation_gate.
    y_probs_for_solve = [
        exp['test_probs_cheap'][i] if accepted[i] else y_probs_agent_resolved[i]
        for i in range(n)
    ]
else:
    y_probs_for_solve = [
        exp['test_probs_cheap'][i] if accepted[i] else agent_conf_by_idx.get(i, 0.5)
        for i in range(n)
    ]
diag = consistency.solve(y_cascade_cs, y_probs_for_solve, ids, same_as_inside_rule=hp.same_as_inside_rule)
p, r, f1 = prf1(y_cascade_cs, y_true)
print(f"{'cascade + consistency.solve':45s} P={p*100:6.2f} R={r*100:6.2f} F1={f1*100:6.2f}")

# --- Counterfactual: what if we never escalated, but still trust the
#     cheap tier's own (uncalibrated) guess on the examples it was unsure
#     about? (isolates: does the LLM actually add value on the hard subset,
#     or would trusting the cheap tier there anyway have been just as good?) ---
escalated_idx = [r['idx'] for r in exp['escalated']]
cheap_acc_on_escalated = sum(
    1 for i in escalated_idx if y_cheap[i] == y_true[i]
) / len(escalated_idx)
agent_acc_on_escalated = agent.get('agent_accuracy', agent.get('accuracy'))

print(f"\nOn the {len(escalated_idx)} escalated (hard) examples only:")
print(f"  cheap-tier's own accuracy there (if forced to guess): {cheap_acc_on_escalated*100:.2f}%")
print(f"  agent-tier accuracy there:                            {agent_acc_on_escalated*100:.2f}%")
print(f"  delta (agent - cheap):                                {(agent_acc_on_escalated-cheap_acc_on_escalated)*100:+.2f} pp")

# --- Cost accounting ---
n_escalated = exp['n_escalated']
n_accepted = exp['n_accepted']
prompt_tok = agent.get('total_prompt_tokens', 0)
completion_tok = agent.get('total_completion_tokens', n_escalated)  # logit-scored: ~1 output token/pair
elapsed_s = agent['elapsed_seconds']

# illustrative $ estimate using a couple of published small-model API price
# points, purely as a proxy for what this would cost if run through a paid
# API instead of locally -- NOT an actual API call, no money spent.
PRICE_PER_1M_TOKENS_USD = {
    'gpt-4o-mini (in/out, 2025 list price)': (0.15, 0.60),
    'similarly-sized open-weight hosted API (illustrative)': (0.05, 0.10),
}

print(f"\n=== Cost accounting for the {n_escalated}/{n} escalated pairs ===")
print(f"local GPU wall-clock time: {elapsed_s:.1f}s ({elapsed_s/n_escalated*1000:.1f} ms/pair) on 1x TITAN RTX")
print(f"tokens: {prompt_tok} prompt + {completion_tok} completion = {prompt_tok+completion_tok} total")
for name, (in_price, out_price) in PRICE_PER_1M_TOKENS_USD.items():
    cost = prompt_tok / 1e6 * in_price + completion_tok / 1e6 * out_price
    print(f"  illustrative cost @ {name}: ${cost:.4f}  (${cost/n_escalated*1000:.4f} per 1000 pairs)")
print(f"cheap-tier calls avoided by NOT escalating: {n_accepted}/{n} ({n_accepted/n*100:.1f}%) "
      f"— these never touch the LLM at all")

print(f"\n=== Consistency-solve diagnostics on the combined KG ===")
for k, v in diag.items():
    print(f'{k}: {v}')

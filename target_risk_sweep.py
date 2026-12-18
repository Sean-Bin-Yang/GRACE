"""Cost-reliability Pareto frontier for the calibrated escalation gate (Phase C),
sweeping target_risk delta -- NO retraining, NO new agent inference. Reuses:
  - existing cheap-tier checkpoints (saved_models/kgc_model_<city>.pkl) for a
    fresh valid-split forward pass (cheap, seconds, needed because
    calibrate_threshold needs raw (confidence, correct) pairs, and only tau
    was persisted from the original delta=0.05 run, not the raw arrays)
  - cached full-test-set cheap+agent predictions already on disk
    (phase_b_agent_fullset_{sin,sea,tor}.json, phase_b_agent_v7_mel.json)
  - the already-calibrated, FIXED agent-tier safety floor per city
    (phase_b_lora_adapter_7b_v7_heldout_<city>_safety_floor.json) -- only the
    cheap-tier gate's target_risk varies across this sweep, matching how the
    deployed system's two gates are calibrated independently.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
import sys

import numpy as np
import torch

import config
from model_functions import prepare_dataset
import calibration
import pickle

CITIES = ['sin', 'tor', 'sea', 'mel']
AGENT_FILES = {
    'sin': 'phase_b_agent_fullset_sin.json',
    'tor': 'phase_b_agent_fullset_tor.json',
    'sea': 'phase_b_agent_fullset_sea.json',
    'mel': 'phase_b_agent_v7_mel.json',
}
SAFETY_FLOOR_FILES = {
    c: f'phase_b_lora_adapter_7b_v7_heldout_{c}_safety_floor.json' for c in CITIES
}
DELTAS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30]


def run_inference(model, data, b_s=32, device='cuda'):
    x_tensor, d_tensor, y_tensor, ids = [data[i] for i in range(len(data))]
    attention_mask = torch.tensor(np.where(x_tensor != 0, 1, 0))
    model.eval()
    y_pred, y_probs = np.array([]), np.array([])
    i = 0
    while i < x_tensor.shape[0]:
        end = min(i + b_s, x_tensor.shape[0])
        x, d, att_mask = x_tensor[i:end], d_tensor[i:end], attention_mask[i:end]
        y_p = model(x, d, att_mask, training=False)
        y_prob = np.exp(np.max(y_p.detach().cpu().numpy(), 1))
        y_p = torch.argmax(y_p, 1).detach().cpu().numpy()
        y_pred = np.concatenate([y_pred, y_p])
        y_probs = np.concatenate([y_probs, y_prob])
        i += b_s
    return y_pred, y_probs, y_tensor.numpy()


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
for city in CITIES:
    print(f'=== {city} ===')
    model_path = f'saved_models/kgc_model_{city}.pkl'
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    model.device = 'cuda'
    model = model.to('cuda')

    valid_path = config.path_prefix + config.kgc_path + city + '/valid' + config.path_suffix
    valid_data = prepare_dataset(valid_path)
    cal_pred, cal_probs, cal_true = run_inference(model, valid_data)
    cal_correct = (cal_pred == cal_true).astype(int)
    del model
    torch.cuda.empty_cache()

    with open(f'phase_b_escalated_{city}.json') as f:
        esc = json.load(f)
    test_true = np.array(esc['test_true'])
    test_pred_cheap = np.array(esc['test_pred_cheap'])
    test_probs_cheap = np.array(esc['test_probs_cheap'])
    n = len(test_true)

    with open(AGENT_FILES[city]) as f:
        agent_data = json.load(f)
    agent_pred_by_idx = {}
    agent_conf_by_idx = {}
    for rec in agent_data['predictions']:
        agent_pred_by_idx[rec['idx']] = rec['agent_pred']
        agent_conf_by_idx[rec['idx']] = rec['agent_confidence']

    with open(SAFETY_FLOOR_FILES[city]) as f:
        safety_floor = json.load(f)['tau']

    city_rows = []
    for delta in DELTAS:
        tau, diag = calibration.calibrate_threshold(cal_probs, cal_correct, delta, 0.1)
        accepted = test_probs_cheap >= tau if np.isfinite(tau) else np.zeros(n, dtype=bool)

        final_pred = np.zeros(n)
        n_agent_trusted = 0
        for i in range(n):
            if accepted[i]:
                final_pred[i] = test_pred_cheap[i]
            else:
                conf = agent_conf_by_idx.get(i)
                if conf is not None and conf >= safety_floor:
                    final_pred[i] = agent_pred_by_idx[i]
                    n_agent_trusted += 1
                else:
                    final_pred[i] = test_pred_cheap[i]  # safety-floor fallback

        p, r, f1 = prf1(final_pred, test_true)
        # empirical risk on the cheap-tier-accepted subset (verify LTT guarantee)
        if accepted.sum() > 0:
            emp_risk = 1 - (test_pred_cheap[accepted] == test_true[accepted]).mean()
        else:
            emp_risk = float('nan')

        coverage = accepted.sum() / n
        escalation_rate = 1 - coverage
        row = dict(delta=delta, tau=float(tau) if np.isfinite(tau) else None,
                   coverage=round(coverage * 100, 1), escalation_rate=round(escalation_rate * 100, 1),
                   emp_risk_on_accepted=round(emp_risk * 100, 2) if not np.isnan(emp_risk) else None,
                   guarantee_held=bool(emp_risk <= delta) if not np.isnan(emp_risk) else True,
                   n_agent_trusted=n_agent_trusted, cascade_f1=round(f1 * 100, 2))
        city_rows.append(row)
        print(f'  delta={delta:<6} coverage={row["coverage"]:>5}%  escal={row["escalation_rate"]:>5}%  '
              f'emp_risk={row["emp_risk_on_accepted"]}  guarantee_held={row["guarantee_held"]}  '
              f'agent_trusted={n_agent_trusted:>4}  cascade_F1={row["cascade_f1"]}')
    results[city] = city_rows

with open('results/pareto_frontier_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print('\nWrote pareto_frontier_results.json')

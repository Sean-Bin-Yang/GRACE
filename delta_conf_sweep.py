"""Parameter sensitivity: sweep the Bonferroni/Clopper-Pearson confidence
level delta_conf (Learn-Then-Test's second parameter, fixed at 0.1
everywhere else in this paper), holding target_risk fixed at the deployed
5%. Reuses cached cheap-tier checkpoints + agent predictions, same pattern
as the target_risk sweep (Pareto frontier, §6.2.4) -- no retraining, no new
agent inference.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
import sys

import numpy as np
import torch
import pickle

import config
from model_functions import prepare_dataset
import calibration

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
TARGET_RISK = 0.05
DELTA_CONFS = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]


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
    agent_pred_by_idx = {r['idx']: r['agent_pred'] for r in agent_data['predictions']}
    agent_conf_by_idx = {r['idx']: r['agent_confidence'] for r in agent_data['predictions']}
    with open(SAFETY_FLOOR_FILES[city]) as f:
        safety_floor = json.load(f)['tau']

    city_rows = []
    for delta_conf in DELTA_CONFS:
        tau, diag = calibration.calibrate_threshold(cal_probs, cal_correct, TARGET_RISK, delta_conf)
        accepted = test_probs_cheap >= tau if np.isfinite(tau) else np.zeros(n, dtype=bool)

        final_pred = np.zeros(n)
        for i in range(n):
            if accepted[i]:
                final_pred[i] = test_pred_cheap[i]
            else:
                conf = agent_conf_by_idx.get(i)
                if conf is not None and conf >= safety_floor:
                    final_pred[i] = agent_pred_by_idx[i]
                else:
                    final_pred[i] = test_pred_cheap[i]

        p, r, f1 = prf1(final_pred, test_true)
        if accepted.sum() > 0:
            emp_risk = 1 - (test_pred_cheap[accepted] == test_true[accepted]).mean()
        else:
            emp_risk = float('nan')
        coverage = accepted.sum() / n
        row = dict(delta_conf=delta_conf, tau=float(tau) if np.isfinite(tau) else None,
                   coverage=round(coverage * 100, 1),
                   emp_risk_on_accepted=round(emp_risk * 100, 2) if not np.isnan(emp_risk) else None,
                   guarantee_held=bool(emp_risk <= TARGET_RISK) if not np.isnan(emp_risk) else True,
                   cascade_f1=round(f1 * 100, 2))
        city_rows.append(row)
        print(f'  delta_conf={delta_conf:<6} coverage={row["coverage"]:>5}%  '
              f'emp_risk={row["emp_risk_on_accepted"]}  guarantee_held={row["guarantee_held"]}  '
              f'cascade_F1={row["cascade_f1"]}')
    results[city] = city_rows

with open('results/delta_conf_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print('\nWrote delta_conf_results.json')

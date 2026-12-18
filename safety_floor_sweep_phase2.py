"""Phase 2 (run under grace38 env): combine phase 1's saved agent
calibration scores with the cheap tier to sweep the safety-floor
target_risk.

Usage: python safety_floor_sweep_phase2.py --city sin --device cuda
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import sys

import numpy as np
import torch
import pickle

import config
from model_functions import prepare_dataset
import calibration

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
parser.add_argument('--device', type=str, default='cuda')
hp = parser.parse_args()

CHEAP_TARGET_RISK = 0.05
DELTA_CONF = 0.1
SAFETY_TARGET_RISKS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]


def run_inference(m, data, b_s=32, device='cuda'):
    x_tensor, d_tensor, y_tensor, ids = [data[i] for i in range(len(data))]
    attention_mask = torch.tensor(np.where(x_tensor != 0, 1, 0))
    m.eval()
    y_pred, y_probs = np.array([]), np.array([])
    i = 0
    while i < x_tensor.shape[0]:
        end = min(i + b_s, x_tensor.shape[0])
        x, d, att_mask = x_tensor[i:end], d_tensor[i:end], attention_mask[i:end]
        y_p = m(x, d, att_mask, training=False)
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


with open(f'results/agent_cal_{hp.city}.json') as f:
    agent_cal = json.load(f)
confidences_arr = np.array(agent_cal['confidences'])
corrects_arr = np.array(agent_cal['corrects'])

with open(f'saved_models/kgc_model_{hp.city}.pkl', 'rb') as f:
    cheap_model = pickle.load(f)
cheap_model.device = hp.device
cheap_model = cheap_model.to(hp.device)
valid_path = config.path_prefix + config.kgc_path + hp.city + '/valid' + config.path_suffix
valid_data = prepare_dataset(valid_path)
cheap_cal_pred, cheap_cal_probs, cheap_cal_true = run_inference(cheap_model, valid_data, device=hp.device)
cheap_cal_correct = (cheap_cal_pred == cheap_cal_true).astype(int)
cheap_tau, _ = calibration.calibrate_threshold(cheap_cal_probs, cheap_cal_correct, CHEAP_TARGET_RISK, DELTA_CONF)
del cheap_model
torch.cuda.empty_cache()

with open(f'phase_b_escalated_{hp.city}.json') as f:
    esc = json.load(f)
test_true = np.array(esc['test_true'])
test_pred_cheap = np.array(esc['test_pred_cheap'])
test_probs_cheap = np.array(esc['test_probs_cheap'])
n = len(test_true)
accepted = test_probs_cheap >= cheap_tau if np.isfinite(cheap_tau) else np.zeros(n, dtype=bool)

agent_file = f'phase_b_agent_fullset_{hp.city}.json' if hp.city != 'mel' else 'phase_b_agent_v7_mel.json'
with open(agent_file) as f:
    agent_data = json.load(f)
agent_pred_by_idx = {r['idx']: r['agent_pred'] for r in agent_data['predictions']}
agent_conf_by_idx = {r['idx']: r['agent_confidence'] for r in agent_data['predictions']}

print(f'=== {hp.city} === cheap_tau={cheap_tau}, coverage={accepted.sum()/n*100:.1f}%')
results = []
for target_risk in SAFETY_TARGET_RISKS:
    safety_tau, _ = calibration.calibrate_threshold(confidences_arr, corrects_arr, target_risk, DELTA_CONF)
    final_pred = np.zeros(n)
    n_agent_trusted = 0
    for i in range(n):
        if accepted[i]:
            final_pred[i] = test_pred_cheap[i]
        else:
            conf = agent_conf_by_idx.get(i)
            if conf is not None and np.isfinite(safety_tau) and conf >= safety_tau:
                final_pred[i] = agent_pred_by_idx[i]
                n_agent_trusted += 1
            else:
                final_pred[i] = test_pred_cheap[i]
    p, r, f1 = prf1(final_pred, test_true)
    n_escalated = n - int(accepted.sum())
    print(f'safety_target_risk={target_risk}: safety_tau={safety_tau}, '
          f'n_agent_trusted={n_agent_trusted}/{n_escalated}, cascade_F1={f1*100:.2f}')
    results.append(dict(city=hp.city, safety_target_risk=target_risk,
                         safety_tau=float(safety_tau) if np.isfinite(safety_tau) else None,
                         n_agent_trusted=n_agent_trusted, n_escalated=n_escalated,
                         cascade_f1=round(f1 * 100, 2)))

out_path = f'results/safety_floor_sweep_{hp.city}.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f'Wrote {out_path}')

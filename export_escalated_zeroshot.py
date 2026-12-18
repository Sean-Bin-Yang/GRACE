"""GRACE-ZS step 1 (grace38 env): cheap tier trained zero-shot on the
POOLED 3-source cities, calibrated on the pooled sources' OWN held-out valid
split (never the target), applied to the target city's real test set.
Zero target-city labels used anywhere in this script -- matches the
constraint GeoKGM's own zero-shot protocol operates under.

Usage: python export_escalated_zeroshot.py --held_out sin --target_risk 0.05 --delta 0.1
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import pickle
import sys

import numpy as np
import pandas as pd
import torch

import config
from model_functions import prepare_dataset
from functions import textualize
import calibration

parser = argparse.ArgumentParser()
parser.add_argument('--held_out', type=str, required=True)
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--target_risk', type=float, default=0.05)
parser.add_argument('--delta', type=float, default=0.1)
hp = parser.parse_args()

model_path = f'saved_models/kgc_model_zs_excl_{hp.held_out}.pkl'
out_path = f'phase_b_escalated_zs_{hp.held_out}.json'


def run_inference(model, data, b_s, device):
    x_tensor, d_tensor, y_tensor, ids = [data[i] for i in range(len(data))]
    attention_mask = torch.tensor(np.where(x_tensor != 0, 1, 0))
    model.eval()
    y_pred = np.array([])
    y_probs = np.array([])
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
    return y_pred, y_probs, y_tensor.numpy(), ids


print(f'Loading zero-shot cheap tier: {model_path} ...')
with open(model_path, 'rb') as f:
    model = pickle.load(f)
model.device = hp.device
model = model.to(hp.device)

# Calibration data: the POOLED source cities' own held-out valid split (never the target)
cal_path = f'data/KGC/zs_excl_{hp.held_out}/valid.csv'
# Target data: the target city's REAL test set (this is what we're evaluating zero-shot on)
test_path = f'data/KGC/{hp.held_out}/test.csv'

print(f'Loading calibration (pooled-source valid) data: {cal_path} ...')
cal_data = prepare_dataset(cal_path)
cal_pred, cal_probs, cal_true, _ = run_inference(model, cal_data, hp.batch_size, hp.device)
cal_correct = (cal_pred == cal_true).astype(int)

print(f'Loading target test data (zero-shot, never seen in training/calibration): {test_path} ...')
test_data = prepare_dataset(test_path)
test_pred, test_probs, test_true, test_ids = run_inference(model, test_data, hp.batch_size, hp.device)

tau, diag = calibration.calibrate_threshold(cal_probs, cal_correct, hp.target_risk, hp.delta)
accepted = calibration.apply_threshold(test_probs, tau)
print(f'tau={tau:.4f}  accepted={int(accepted.sum())}/{len(accepted)}')

df = pd.read_csv(test_path, index_col=0)
cols = df.columns
assert df.shape[0] == len(test_true), 'row-order assumption broken between prepare_dataset and raw CSV'

escalated_rows = []
n = len(test_true)
for i in range(n):
    if accepted[i]:
        continue
    this_row = df.iloc[i]
    id1, lat1, lon1, e1, id2, lat2, lon2, e2 = textualize(this_row, cols)
    escalated_rows.append({
        'idx': i,
        'id_h': test_ids[i][0], 'id_t': test_ids[i][1],
        'text_h': e1, 'text_t': e2,
        'lat_h': lat1, 'lon_h': lon1, 'lat_t': lat2, 'lon_t': lon2,
        'true_label': int(test_true[i]),
        'cheap_pred': int(test_pred[i]),
        'cheap_prob': float(test_probs[i]),
    })

out = {
    'city': hp.held_out, 'mode': 'zero-shot (pooled 3-source cheap tier + cross-city calibration)',
    'tau': float(tau), 'target_risk': hp.target_risk, 'delta': hp.delta,
    'n_total': n, 'n_accepted': int(accepted.sum()), 'n_escalated': len(escalated_rows),
    'test_true': [int(v) for v in test_true],
    'test_pred_cheap': [int(v) for v in test_pred],
    'test_probs_cheap': [float(v) for v in test_probs],
    'accepted': [bool(v) for v in accepted],
    'ids': test_ids,
    'escalated': escalated_rows,
}
with open(out_path, 'w') as f:
    json.dump(out, f)

print(f'Exported {len(escalated_rows)}/{n} escalated pairs (+ full test arrays) to {out_path}')

"""Phase B step 1 (run under grace38 env — needs the trained BERT model).

Runs the cheap tier (BERT classifier) plus the Phase C calibrated
abstention gate on a city's test set, then exports everything the agent
tier and the final combiner need to a single JSON file:
  - per-example true label, cheap-tier prediction/confidence, entity ids
    (for the whole test set, so the combiner can reconstruct the full KG)
  - raw entity text + coordinates for exactly the escalated (abstained)
    subset (for the LLM prompts)

Usage: python export_escalated.py --city sin --target_risk 0.05 --delta 0.1
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import pickle
import numpy as np
import pandas as pd
import torch

import config
from model_functions import prepare_dataset
from functions import textualize
import calibration

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, default='sin')
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--model_path', type=str, default=None)
parser.add_argument('--target_risk', type=float, default=0.05)
parser.add_argument('--delta', type=float, default=0.1)
parser.add_argument('--out', type=str, default=None)
hp = parser.parse_args()
model_path = hp.model_path or ('saved_models/kgc_model_%s.pkl' % hp.city)
out_path = hp.out or ('phase_b_escalated_%s.json' % hp.city)


def run_inference(model, data, b_s, device):
    x_tensor, d_tensor, y_tensor, ids = [data[i] for i in range(len(data))]
    attention_mask = torch.tensor(np.where(x_tensor != 0, 1, 0))

    model.eval()
    y_pred = np.array([])
    y_probs = np.array([])
    i = 0
    while i < x_tensor.shape[0]:
        if i + b_s > x_tensor.shape[0]:
            x, d, att_mask = x_tensor[i:], d_tensor[i:], attention_mask[i:]
        else:
            x, d, att_mask = x_tensor[i:i + b_s], d_tensor[i:i + b_s], attention_mask[i:i + b_s]

        y_p = model(x, d, att_mask, training=False)
        if device == 'cuda':
            y_prob = np.exp(np.max(y_p.detach().cpu().numpy(), 1))
            y_p = torch.argmax(y_p, 1).detach().cpu().numpy()
        else:
            y_prob = np.exp(np.max(y_p.detach().numpy(), 1))
            y_p = torch.argmax(y_p, 1).detach().numpy()

        y_pred = np.concatenate([y_pred, y_p])
        y_probs = np.concatenate([y_probs, y_prob])
        i += b_s

    return y_pred, y_probs, y_tensor.numpy(), ids


print(f'Loading saved model from {model_path} ...')
with open(model_path, 'rb') as f:
    model = pickle.load(f)
model.device = hp.device
model = model.to(hp.device)

valid_path = config.path_prefix + config.kgc_path + hp.city + '/valid' + config.path_suffix
test_path = config.path_prefix + config.kgc_path + hp.city + '/test' + config.path_suffix

print(f'Loading calibration (valid) data: {valid_path} ...')
valid_data = prepare_dataset(valid_path)
cal_pred, cal_probs, cal_true, _ = run_inference(model, valid_data, hp.batch_size, hp.device)
cal_correct = (cal_pred == cal_true).astype(int)

print(f'Loading test data: {test_path} ...')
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
    'city': hp.city,
    'tau': float(tau),
    'target_risk': hp.target_risk,
    'delta': hp.delta,
    'n_total': n,
    'n_accepted': int(accepted.sum()),
    'n_escalated': len(escalated_rows),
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

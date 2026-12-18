"""Phase B fine-tuning step 1 (run under grace38 env — needs the trained
BERT model). For a given city, computes that city's own Phase C calibrated
threshold (on its valid split) and applies it to the city's TRAIN split,
exporting the examples the cheap tier itself finds hard (below threshold)
— i.e. training data for the agent tier that mirrors what it will actually
see once deployed in the cascade, not a random/representative sample.

Usage: python export_finetune_data.py --city tor --target_risk 0.05 --delta 0.1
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
parser.add_argument('--city', type=str, default='tor')
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--model_path', type=str, default=None)
parser.add_argument('--target_risk', type=float, default=0.05)
parser.add_argument('--delta', type=float, default=0.1)
parser.add_argument('--out', type=str, default=None)
hp = parser.parse_args()
model_path = hp.model_path or ('saved_models/kgc_model_%s.pkl' % hp.city)
out_path = hp.out or ('phase_b_finetune_hard_%s.json' % hp.city)


def run_inference(model, data, b_s, device):
    x_tensor, d_tensor, y_tensor, ids = [data[i] for i in range(len(data))]
    attention_mask = torch.tensor(np.where(x_tensor != 0, 1, 0))
    model.eval()
    y_pred, y_probs = np.array([]), np.array([])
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
train_path = config.path_prefix + config.kgc_path + hp.city + '/train' + config.path_suffix

print(f'Calibrating on {valid_path} ...')
valid_data = prepare_dataset(valid_path)
cal_pred, cal_probs, cal_true, _ = run_inference(model, valid_data, hp.batch_size, hp.device)
cal_correct = (cal_pred == cal_true).astype(int)
tau, diag = calibration.calibrate_threshold(cal_probs, cal_correct, hp.target_risk, hp.delta)
print(f'tau={tau:.4f}')

print(f'Scoring TRAIN split: {train_path} ...')
train_data = prepare_dataset(train_path)
train_pred, train_probs, train_true, train_ids = run_inference(model, train_data, hp.batch_size, hp.device)
hard_mask = calibration.apply_threshold(train_probs, tau) == False  # noqa: E712 -- below threshold = hard

df = pd.read_csv(train_path, index_col=0)
cols = df.columns
assert df.shape[0] == len(train_true)

hard_rows = []
for i in range(len(train_true)):
    if not hard_mask[i]:
        continue
    this_row = df.iloc[i]
    id1, lat1, lon1, e1, id2, lat2, lon2, e2 = textualize(this_row, cols)
    hard_rows.append({
        'city': hp.city, 'id_h': train_ids[i][0], 'id_t': train_ids[i][1],
        'text_h': e1, 'text_t': e2,
        'lat_h': lat1, 'lon_h': lon1, 'lat_t': lat2, 'lon_t': lon2,
        'true_label': int(train_true[i]),
    })

with open(out_path, 'w') as f:
    json.dump({'city': hp.city, 'tau': float(tau), 'n_train': len(train_true),
               'n_hard': len(hard_rows), 'hard': hard_rows}, f)

print(f'Exported {len(hard_rows)}/{len(train_true)} hard TRAIN examples from {hp.city} to {out_path}')

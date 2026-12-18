"""Re-runs the cheap-tier BERT model on the VALID split only (needed to fit
both Learn-Then-Test's tau and the naive-calibration baseline's threshold --
the original export_escalated.py computes this internally but discards it
after fitting tau). CPU/GPU minutes, no LLM involved.

Usage: python export_valid_preds.py --city sin
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import pickle
import sys

import numpy as np
import torch

import config
from model_functions import prepare_dataset

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--batch_size', type=int, default=32)
hp = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
model_path = f'{BASE}/saved_models/kgc_model_{hp.city}.pkl'
valid_path = f'{BASE}/data/KGC/{hp.city}/valid.csv'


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


print(f'Loading {model_path} ...')
with open(model_path, 'rb') as f:
    model = pickle.load(f)
model.device = hp.device
model = model.to(hp.device)

valid_data = prepare_dataset(valid_path)
val_pred, val_probs, val_true, _ = run_inference(model, valid_data, hp.batch_size, hp.device)
val_correct = (val_pred == val_true).astype(int)

out = {
    'city': hp.city,
    'n_valid': len(val_true),
    'valid_pred': [int(v) for v in val_pred],
    'valid_probs': [float(v) for v in val_probs],
    'valid_true': [int(v) for v in val_true],
    'valid_correct': [int(v) for v in val_correct],
}
out_path = f'{BASE}/phase_c_valid_preds_{hp.city}.json'
with open(out_path, 'w') as f:
    json.dump(out, f)
print(f'Wrote {out_path}: {len(val_true)} valid examples')

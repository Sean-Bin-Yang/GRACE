"""Zero-shot analog of export_valid_escalated_rows.py: builds the ESCALATED
subset of a target city's own VALID split, using the ZERO-SHOT cheap tier
(trained on the pooled OTHER 3 cities, zero target-city data) and ITS OWN
escalation threshold (from phase_b_escalated_zs_<city>.json), rather than
reusing the 100%-data regime's cheap tier/threshold. This is the file the
zero-shot (ZS) relation gate should calibrate against for a properly
matched, non-leaking valid-split population -- fixing the methodological
gap flagged in the paper draft (ZS's relation gate previously reused the
100%-data regime's phase_c_valid_agent_<city>.json).

Usage: python export_valid_escalated_zeroshot.py --city sin --device cuda
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import pickle

import numpy as np
import pandas as pd
import torch

from model_functions import prepare_dataset
from functions import textualize

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--batch_size', type=int, default=32)
hp = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))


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
    return y_pred, y_probs, y_tensor.numpy()


model_path = f'{BASE}/saved_models/kgc_model_zs_excl_{hp.city}.pkl'
print(f'Loading zero-shot cheap tier: {model_path} ...')
with open(model_path, 'rb') as f:
    model = pickle.load(f)
model.device = hp.device
model = model.to(hp.device)

valid_path = f'{BASE}/data/KGC/{hp.city}/valid.csv'
print(f'Scoring target city own valid split (zero target-city data used in training): {valid_path} ...')
valid_data = prepare_dataset(valid_path)
valid_pred, valid_probs, valid_true = run_inference(model, valid_data, hp.batch_size, hp.device)

exp = json.load(open(f'{BASE}/phase_b_escalated_zs_{hp.city}.json'))
tau = exp['tau']

df = pd.read_csv(valid_path, index_col=0)
cols = df.columns
assert df.shape[0] == len(valid_true)

rows = []
for i in range(len(valid_true)):
    if valid_probs[i] >= tau:
        continue  # accepted by the zero-shot cheap tier, not escalated
    row = df.iloc[i]
    id1, lat1, lon1, e1, id2, lat2, lon2, e2 = textualize(row, cols)
    rows.append({
        'idx': i, 'id_h': id1, 'id_t': id2,
        'text_h': e1, 'text_t': e2,
        'lat_h': lat1, 'lon_h': lon1, 'lat_t': lat2, 'lon_t': lon2,
        'true_label': int(valid_true[i]),
        'cheap_pred': int(valid_pred[i]),
        'cheap_prob': float(valid_probs[i]),
    })

out = {'city': hp.city, 'tau': float(tau), 'n_valid': len(valid_true), 'n_escalated': len(rows), 'escalated': rows}
out_path = f'{BASE}/phase_c_valid_escalated_zs_{hp.city}.json'
with open(out_path, 'w') as f:
    json.dump(out, f)
print(f'Wrote {out_path}: {len(rows)}/{len(valid_true)} valid-split pairs escalated (tau={tau:.4f})')

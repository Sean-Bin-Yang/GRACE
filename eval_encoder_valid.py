"""Compares BERT-cheap-tier vs GeoLM-cheap-tier on a city's VALID split only
(never test) -- the legitimate, non-test-leaking signal for deciding which
encoder GRACE's cheap tier should use for that city, in the same spirit as
the C7 agent-tier viability gate (decide from valid, apply to test).

Usage: python eval_encoder_valid.py --city sin --device cuda
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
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


def run_inference(model, data, b_s, device):
    x_tensor, d_tensor, y_tensor, ids = [data[i] for i in range(len(data))]
    attention_mask = torch.tensor(np.where(x_tensor != 0, 1, 0))
    model.eval()
    y_pred = np.array([])
    i = 0
    while i < x_tensor.shape[0]:
        end = min(i + b_s, x_tensor.shape[0])
        x, d, att_mask = x_tensor[i:end], d_tensor[i:end], attention_mask[i:end]
        y_p = model(x, d, att_mask, training=False)
        y_p = torch.argmax(y_p, 1).detach().cpu().numpy()
        y_pred = np.concatenate([y_pred, y_p])
        i += b_s
    return y_pred, y_tensor.numpy()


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


valid_path = f'data/KGC/{hp.city}/valid.csv'

results = {}
for name, model_path, tok in [
    ('bert', f'saved_models/kgc_model_{hp.city}.pkl', 'bert'),
    ('geolm', f'saved_models/kgc_model_geolm_{hp.city}.pkl', 'geolm'),
]:
    print(f'Loading {model_path} ...')
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    model.device = hp.device
    model = model.to(hp.device)

    valid_data = prepare_dataset(valid_path, tokenizer=tok)
    y_pred, y_true = run_inference(model, valid_data, hp.batch_size, hp.device)
    p, r, f1 = prf1(y_pred, y_true)
    results[name] = (p, r, f1)
    print(f'{name}: VALID P={p*100:.2f} R={r*100:.2f} F1={f1*100:.2f}')
    del model
    torch.cuda.empty_cache()

print(f'\n=== {hp.city} VALID-split encoder comparison (non-test-leaking selection signal) ===')
bp, br, bf1 = results['bert']
gp, gr, gf1 = results['geolm']
print(f'BERT:  P={bp*100:.2f} R={br*100:.2f} F1={bf1*100:.2f}')
print(f'GeoLM: P={gp*100:.2f} R={gr*100:.2f} F1={gf1*100:.2f}')
winner = 'GeoLM' if gf1 > bf1 else 'BERT'
print(f'Selected encoder for {hp.city} (by valid F1): {winner}')

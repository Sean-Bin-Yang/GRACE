"""Evaluates a GeoLM-encoder cheap-tier checkpoint on its city's own test set --
same P/R/F1 definition as eval_consistency.py's 'no_refinement' row, so
directly comparable to the 'Cheap-tier only, no refinement' row already in
the paper's headline table (§6.0.1).

Usage: python eval_geolm.py --city sin --device cuda:0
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

config.model_names['geolm'] = 'outputs/geolm-base-cased-local'

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--batch_size', type=int, default=32)
hp = parser.parse_args()

model_path = f'saved_models/kgc_model_geolm_{hp.city}.pkl'
print(f'Loading {model_path} ...')
with open(model_path, 'rb') as f:
    model = pickle.load(f)
model.device = hp.device
model = model.to(hp.device)

test_path = f'data/KGC/{hp.city}/test.csv'
print(f'Loading test data (geolm tokenizer): {test_path} ...')
test_data = prepare_dataset(test_path, tokenizer='geolm')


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


y_pred, y_true = run_inference(model, test_data, hp.batch_size, hp.device)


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


p, r, f1 = prf1(y_pred, y_true)
print(f'\n=== GeoLM-encoder cheap tier on {hp.city} test set (no refinement) ===')
print(f'P={p*100:.2f} R={r*100:.2f} F1={f1*100:.2f}')

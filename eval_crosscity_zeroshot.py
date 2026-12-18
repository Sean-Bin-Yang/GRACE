"""Cross-city zero-shot evaluation of existing per-city cheap-tier checkpoints
(both BERT and GeoLM encoders). Each checkpoint was trained ONLY on its own
city's train split (GTMiner's own protocol) -- evaluating it on a DIFFERENT
city's test split is a genuine zero-shot transfer test, at the exact same
granularity as GeoKGM's own Table 3 (single source city -> each other city).
No new training needed; this is pure inference reuse of existing checkpoints.

Usage: python eval_crosscity_zeroshot.py --encoder bert --device cuda
       python eval_crosscity_zeroshot.py --encoder geolm --device cuda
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

CITIES = ['sin', 'tor', 'sea', 'mel']

parser = argparse.ArgumentParser()
parser.add_argument('--encoder', type=str, required=True, choices=['bert', 'geolm'])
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


tok = hp.encoder  # 'bert' or 'geolm', matches prepare_dataset's tokenizer arg
suffix = '' if hp.encoder == 'bert' else '_geolm'
if hp.encoder == 'geolm':
    config.model_names['geolm'] = 'outputs/geolm-base-cased-local'

results = {}
for source in CITIES:
    model_path = f'saved_models/kgc_model{suffix}_{source}.pkl'
    print(f'\n=== Loading source model: {model_path} ===')
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    model.device = hp.device
    model = model.to(hp.device)

    for target in CITIES:
        test_path = f'data/KGC/{target}/test.csv'
        test_data = prepare_dataset(test_path, tokenizer=tok)
        y_pred, y_true = run_inference(model, test_data, hp.batch_size, hp.device)
        p, r, f1 = prf1(y_pred, y_true)
        tag = 'IN-DOMAIN' if source == target else 'zero-shot'
        print(f'[{hp.encoder}] source={source} target={target} ({tag}): P={p*100:.2f} R={r*100:.2f} F1={f1*100:.2f}')
        results[(source, target)] = (p, r, f1)
    del model
    torch.cuda.empty_cache()

print(f'\n\n=== SUMMARY ({hp.encoder}) ===')
print('source,target,P,R,F1')
for (source, target), (p, r, f1) in results.items():
    print(f'{source},{target},{p*100:.2f},{r*100:.2f},{f1*100:.2f}')

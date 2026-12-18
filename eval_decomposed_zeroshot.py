"""Evaluates the 2-stage decomposed zero-shot pipeline end-to-end on a
held-out target city's REAL test set, combining stage-1 (same_as vs not)
and stage-2 (inside/serves/no_relationship) predictions back into the
original 4-way label space (config.relationships), so the result is
directly comparable to BERT-ZS's monolithic 4-way zero-shot number via the
same prf1() formula used everywhere else in this project.

Usage: python eval_decomposed_zeroshot.py --held_out sin --device cuda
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
parser.add_argument('--held_out', type=str, required=True)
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


test_path = f'data/KGC/{hp.held_out}/test.csv'

# --- Stage 1: same_as vs not (binary) ---
model_path1 = f'saved_models/kgc_model_zs_stage1_excl_{hp.held_out}.pkl'
print(f'Loading stage-1 model: {model_path1}')
with open(model_path1, 'rb') as f:
    model1 = pickle.load(f)
model1.device = hp.device
model1 = model1.to(hp.device)
test_data = prepare_dataset(test_path)
y_true_raw = test_data[2].numpy()  # original 4-way true labels, for final scoring
stage1_pred, _ = run_inference(model1, test_data, hp.batch_size, hp.device)
del model1
torch.cuda.empty_cache()

# --- Stage 2: inside/serves/no_relationship (3-way), only on stage1's non-same_as predictions ---
model_path2 = f'saved_models/kgc_model_zs_stage2_excl_{hp.held_out}.pkl'
print(f'Loading stage-2 model: {model_path2}')
with open(model_path2, 'rb') as f:
    model2 = pickle.load(f)
model2.device = hp.device
model2 = model2.to(hp.device)
# Run stage-2 on the FULL test set (cheap enough; only its predictions on
# stage1's non-same_as-predicted rows are actually used downstream)
stage2_pred, _ = run_inference(model2, test_data, hp.batch_size, hp.device)
del model2
torch.cuda.empty_cache()

# --- Combine back into original 4-way space: config.relationships =
#     {NO_RELATIONSHIP:0, SAME_AS:1, INSIDE:2, SERVES:3}; stage2 remap was
#     {no_rel:0, inside:1, serves:2} -> invert to {0:0, 1:2, 2:3} ---
stage2_to_orig = {0: 0, 1: 2, 2: 3}
n = len(y_true_raw)
final_pred = np.zeros(n)
for i in range(n):
    if stage1_pred[i] == 1:
        final_pred[i] = 1  # same_as
    else:
        final_pred[i] = stage2_to_orig[int(stage2_pred[i])]

p, r, f1 = prf1(final_pred, y_true_raw)
print(f'\n=== Decomposed zero-shot pipeline, target={hp.held_out} (pooled 3-source, no target labels) ===')
print(f'P={p*100:.2f} R={r*100:.2f} F1={f1*100:.2f}')

# Diagnostic: stage-1 own accuracy (same_as vs not) on this target, to check the hypothesis directly
stage1_true = (y_true_raw == 1).astype(int)
stage1_acc = (stage1_pred == stage1_true).mean()
print(f'Stage-1 (same_as vs not) accuracy on target: {stage1_acc*100:.2f}%')

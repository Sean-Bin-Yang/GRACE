"""One-off evaluation script: compares no-refinement / GTMiner's
extend()+repair() / the new consistency.solve() on the same raw model
predictions, using the already-trained saved model (saved_models/kgc_model.pkl).

Usage: python eval_consistency.py --city sin --device cuda
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import pickle
import copy
import numpy as np
import torch

import config
from model_functions import prepare_dataset
from refinement import extend, repair
import consistency

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, default='sin')
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--model_path', type=str, default=None)
hp = parser.parse_args()
model_path = hp.model_path or config.save_path_kgc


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

    return y_pred, y_probs, y_tensor, ids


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


print(f'Loading saved model from {model_path} ...')
with open(model_path, 'rb') as f:
    model = pickle.load(f)
model.device = hp.device
model = model.to(hp.device)

test_path = config.path_prefix + config.kgc_path + hp.city + '/test' + config.path_suffix
print(f'Loading test data: {test_path} ...')
test_data = prepare_dataset(test_path)

print('Running inference (single forward pass, raw predictions cached)...')
y_pred_raw, y_probs, y_true, ids = run_inference(model, test_data, hp.batch_size, hp.device)

print('\n=== Raw KG-consistency violations (before any refinement) ===')
multi_parent, cycles = consistency.count_inside_violations(y_pred_raw, ids)
print(f'INSIDE multi-parent conflicts: {multi_parent}')
print(f'INSIDE cycles: {cycles}')

results = {}

p, r, f1 = prf1(y_pred_raw, y_true)
results['no_refinement'] = (p, r, f1)

y_pred_er = copy.deepcopy(y_pred_raw)
repair(y_pred_er, y_probs, ids)
extend(y_pred_er, ids)
p, r, f1 = prf1(y_pred_er, y_true)
results['extend_repair (GTMiner original)'] = (p, r, f1)

y_pred_cs_greedy = copy.deepcopy(y_pred_raw)
diag_greedy = consistency.solve(y_pred_cs_greedy, y_probs, ids, method='greedy')
p, r, f1 = prf1(y_pred_cs_greedy, y_true)
results['consistency.solve (greedy heuristic)'] = (p, r, f1)

y_pred_cs_exact = copy.deepcopy(y_pred_raw)
diag_exact = consistency.solve(y_pred_cs_exact, y_probs, ids, method='exact')
p, r, f1 = prf1(y_pred_cs_exact, y_true)
results['consistency.solve (exact, provably optimal)'] = (p, r, f1)

print('\n=== Results on', hp.city, 'test set (', len(y_true), 'triples ) ===')
print(f"{'Variant':45s} {'P':>8s} {'R':>8s} {'F1':>8s}")
for name, (p, r, f1) in results.items():
    print(f'{name:45s} {p*100:8.2f} {r*100:8.2f} {f1*100:8.2f}')

print('\n=== consistency.solve(method="greedy") diagnostics ===')
for k, v in diag_greedy.items():
    print(f'{k}: {v}')

print('\n=== consistency.solve(method="exact") diagnostics ===')
for k, v in diag_exact.items():
    print(f'{k}: {v}')

greedy_weight = sum(y_probs[i] for i in range(len(y_pred_cs_greedy)) if y_pred_cs_greedy[i] == config.relationships['INSIDE'])
exact_weight = diag_exact['total_weight_achieved']
gap = exact_weight - greedy_weight
print(f'\nTotal INSIDE confidence-weight retained: greedy={greedy_weight:.3f}  exact={exact_weight:.3f}  gap={gap:.3f}')

multi_parent_after, cycles_after = consistency.count_inside_violations(y_pred_cs_exact, ids)
print(f'\nINSIDE multi-parent conflicts remaining after exact solve: {multi_parent_after}')
print(f'INSIDE cycles remaining after exact solve: {cycles_after}')

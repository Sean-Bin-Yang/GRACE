"""Phase C: confidence calibration / selective-prediction (abstention) layer.

Calibrates a confidence threshold on the model's own valid split with a
Learn-Then-Test style, Bonferroni-corrected Clopper-Pearson guarantee
(Angelopoulos & Bates, 2022): "with probability >= 1-delta over the
calibration draw, the true error rate among test predictions with
confidence >= tau is <= target_risk." Applies it on the held-out test
split and reports whether the guarantee held, plus the resulting
coverage/abstention rate.

Usage: python eval_calibration.py --city sin --target_risk 0.05 --delta 0.1
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import pickle
import numpy as np
import torch

import config
from model_functions import prepare_dataset
import calibration

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, default='sin')
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--model_path', type=str, default=None)
parser.add_argument('--target_risk', type=float, default=0.05)
parser.add_argument('--delta', type=float, default=0.1)
hp = parser.parse_args()
model_path = hp.model_path or ('saved_models/kgc_model_%s.pkl' % hp.city)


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

    return y_pred, y_probs, y_tensor.numpy()


print(f'Loading saved model from {model_path} ...')
with open(model_path, 'rb') as f:
    model = pickle.load(f)
model.device = hp.device
model = model.to(hp.device)

valid_path = config.path_prefix + config.kgc_path + hp.city + '/valid' + config.path_suffix
test_path = config.path_prefix + config.kgc_path + hp.city + '/test' + config.path_suffix

print(f'Loading calibration (valid) data: {valid_path} ...')
valid_data = prepare_dataset(valid_path)
cal_pred, cal_probs, cal_true = run_inference(model, valid_data, hp.batch_size, hp.device)
cal_correct = (cal_pred == cal_true).astype(int)

print(f'Loading test data: {test_path} ...')
test_data = prepare_dataset(test_path)
test_pred, test_probs, test_true = run_inference(model, test_data, hp.batch_size, hp.device)
test_correct = (test_pred == test_true).astype(int)

print(f'\nRaw (no abstention) test accuracy: {test_correct.mean()*100:.2f}% over {len(test_true)} examples')

tau, diag = calibration.calibrate_threshold(cal_probs, cal_correct, hp.target_risk, hp.delta)
print('\n=== Calibration (on valid split,', len(cal_true), 'examples ) ===')
for k, v in diag.items():
    print(f'{k}: {v}')
print(f'tau: {tau:.4f}')

accepted = calibration.apply_threshold(test_probs, tau)
n_accept = int(accepted.sum())
n_total = len(test_probs)
coverage = n_accept / n_total if n_total else 0.0
risk = float((1 - test_correct[accepted]).mean()) if n_accept else float('nan')
guarantee_held = (n_accept == 0) or (risk <= hp.target_risk)

print('\n=== Applied to test split ===')
print(f'coverage (accepted / total): {coverage*100:.2f}% ({n_accept}/{n_total})')
print(f'empirical risk on accepted: {risk*100:.2f}% (target <= {hp.target_risk*100:.2f}%)')
print(f'guarantee held: {guarantee_held}')
print(f'abstained (would route to consistency-solve/human review): {n_total - n_accept}')

print('\n=== Coverage-risk curve (test split, diagnostic, not the calibrated guarantee) ===')
curve = calibration.coverage_risk_curve(test_probs, test_correct, n_points=10)
print(f"{'coverage':>10s} {'risk':>10s}")
for cov, r in curve:
    print(f'{cov*100:9.1f}% {r*100:9.2f}%')

"""Evaluates the in-domain training-data-size robustness ablation: for each
(city, data_fraction) cheap-tier checkpoint, calibrate the escalation gate
(target_risk=5%, matching the deployed system) on that city's OWN valid.csv,
apply to test.csv, combine with the SAME cached agent+safety-floor
predictions used everywhere else (agent doesn't change -- only the cheap
tier's training-data volume varies), compute cascade F1.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
import sys

import numpy as np
import torch
import pickle

import config
from model_functions import prepare_dataset
import calibration

CITY_NAMES = {'sin': 'Singapore', 'tor': 'Toronto', 'sea': 'Seattle', 'mel': 'Melbourne'}
AGENT_FILES = {
    'sin': 'phase_b_agent_fullset_sin.json',
    'tor': 'phase_b_agent_fullset_tor.json',
    'sea': 'phase_b_agent_fullset_sea.json',
    'mel': 'phase_b_agent_v7_mel.json',
}
SAFETY_FLOOR_FILES = {
    c: f'phase_b_lora_adapter_7b_v7_heldout_{c}_safety_floor.json' for c in CITY_NAMES
}
TARGET_RISK = 0.05


def run_inference(model, data, b_s=32, device='cuda'):
    x_tensor, d_tensor, y_tensor, ids = [data[i] for i in range(len(data))]
    attention_mask = torch.tensor(np.where(x_tensor != 0, 1, 0))
    model.eval()
    y_pred, y_probs = np.array([]), np.array([])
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


def evaluate_checkpoint(city, model_path, valid_dir_suffix):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    model.device = 'cuda'
    model = model.to('cuda')

    valid_path = config.path_prefix + config.kgc_path + valid_dir_suffix + '/valid' + config.path_suffix
    valid_data = prepare_dataset(valid_path)
    cal_pred, cal_probs, cal_true = run_inference(model, valid_data)
    cal_correct = (cal_pred == cal_true).astype(int)
    del model
    torch.cuda.empty_cache()

    with open(f'phase_b_escalated_{city}.json') as f:
        esc = json.load(f)
    test_true = np.array(esc['test_true'])
    n = len(test_true)

    # this checkpoint's own cheap-tier prediction on the REAL test set is
    # NOT cached (only the original 100% checkpoint's is) -- need a forward
    # pass on test too, using the SAME loaded model (before we deleted it) --
    # reload not needed since we run test inference before cleanup below
    return cal_probs, cal_correct, test_true, n, model_path


import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument('--cities', type=str, default='sin,tor,sea,mel')
_parser.add_argument('--fracs', type=str, default='20,40,60,80,100')
_args = _parser.parse_args()
_cities_to_run = _args.cities.split(',')
_fracs_to_run = [int(x) for x in _args.fracs.split(',')]

results = {}
for city in _cities_to_run:
    print(f'=== {city} ===')
    with open(AGENT_FILES[city]) as f:
        agent_data = json.load(f)
    agent_pred_by_idx = {r['idx']: r['agent_pred'] for r in agent_data['predictions']}
    agent_conf_by_idx = {r['idx']: r['agent_confidence'] for r in agent_data['predictions']}
    with open(SAFETY_FLOOR_FILES[city]) as f:
        safety_floor = json.load(f)['tau']

    city_rows = []
    for frac in _fracs_to_run:
        if frac == 100:
            model_path = f'saved_models/kgc_model_{city}.pkl'.replace('saved_models', 'saved_models')
            city_dir = city
        else:
            model_path = f'saved_models/kgc_model_datasize_{city}_{frac}.pkl'
            city_dir = f'datasize_{city}_{frac}'

        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        model.device = 'cuda'
        model = model.to('cuda')

        valid_path = config.path_prefix + config.kgc_path + city_dir + '/valid' + config.path_suffix
        test_path = config.path_prefix + config.kgc_path + city_dir + '/test' + config.path_suffix
        valid_data = prepare_dataset(valid_path)
        test_data = prepare_dataset(test_path)

        cal_pred, cal_probs, cal_true = run_inference(model, valid_data)
        cal_correct = (cal_pred == cal_true).astype(int)
        test_pred, test_probs, test_true = run_inference(model, test_data)
        del model
        torch.cuda.empty_cache()

        tau, diag = calibration.calibrate_threshold(cal_probs, cal_correct, TARGET_RISK, 0.1)
        n = len(test_true)
        accepted = test_probs >= tau if np.isfinite(tau) else np.zeros(n, dtype=bool)

        final_pred = np.zeros(n)
        n_agent_trusted = 0
        for i in range(n):
            if accepted[i]:
                final_pred[i] = test_pred[i]
            else:
                conf = agent_conf_by_idx.get(i)
                if conf is not None and conf >= safety_floor:
                    final_pred[i] = agent_pred_by_idx[i]
                    n_agent_trusted += 1
                else:
                    final_pred[i] = test_pred[i]

        p, r, f1 = prf1(final_pred, test_true)
        cheap_only_f1 = prf1(test_pred, test_true)[2]
        coverage = accepted.sum() / n
        row = dict(frac=frac, tau=float(tau) if np.isfinite(tau) else None,
                   coverage=round(coverage * 100, 1), cheap_only_f1=round(cheap_only_f1 * 100, 2),
                   n_agent_trusted=n_agent_trusted, cascade_f1=round(f1 * 100, 2))
        city_rows.append(row)
        print(f'  frac={frac:>3}%  coverage={row["coverage"]:>5}%  cheap_only_F1={row["cheap_only_f1"]:>6}  '
              f'agent_trusted={n_agent_trusted:>4}  cascade_F1={row["cascade_f1"]}')
    results[city] = city_rows

out_file = 'results/datasize_results.json'
try:
    with open(out_file) as f:
        existing = json.load(f)
except FileNotFoundError:
    existing = {}
existing.update(results)
with open(out_file, 'w') as f:
    json.dump(existing, f, indent=2)
print(f'\nWrote/merged {out_file} (cities now present: {list(existing.keys())})')

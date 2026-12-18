"""Calibration sample-efficiency curve: how much of the validation split does
the Learn-Then-Test gate actually need? Sweeps the FRACTION of each city's
calibration (valid) split used to fit tau, at the deployed target_risk
delta=0.05 -- NO retraining, NO new agent inference. Reuses the exact same
loading pattern as target_risk_sweep.py:
  - existing cheap-tier checkpoints (saved_models/kgc_model_<city>.pkl) for a
    fresh valid-split forward pass (calibrate_threshold needs raw
    (confidence, correct) pairs, not just the persisted tau)
  - cached full-test-set cheap+agent predictions already on disk
    (phase_b_agent_fullset_{sin,sea,tor}.json, phase_b_agent_v7_mel.json)
  - the already-calibrated, FIXED agent-tier safety floor per city
    (phase_b_lora_adapter_7b_v7_heldout_<city>_safety_floor.json)

For each fraction we draw N_SEEDS random subsamples (without replacement) of
the valid split, recalibrate tau on each, and apply it to the *same* held-out
test set, so the only thing varying across seeds at a fixed fraction is which
calibration examples were seen. Fraction 1.0 is the deployed operating point.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json

import numpy as np
import torch

import config
from model_functions import prepare_dataset
import calibration
import pickle

CITIES = ['sin', 'tor', 'sea', 'mel']
AGENT_FILES = {
    'sin': 'phase_b_agent_fullset_sin.json',
    'tor': 'phase_b_agent_fullset_tor.json',
    'sea': 'phase_b_agent_fullset_sea.json',
    'mel': 'phase_b_agent_v7_mel.json',
}
SAFETY_FLOOR_FILES = {
    c: f'phase_b_lora_adapter_7b_v7_heldout_{c}_safety_floor.json' for c in CITIES
}
FRACTIONS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
N_SEEDS = 5
DELTA = 0.05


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


results = {}
for city in CITIES:
    print(f'=== {city} ===')
    model_path = f'saved_models/kgc_model_{city}.pkl'
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    model.device = 'cuda'
    model = model.to('cuda')

    valid_path = config.path_prefix + config.kgc_path + city + '/valid' + config.path_suffix
    valid_data = prepare_dataset(valid_path)
    cal_pred, cal_probs, cal_true = run_inference(model, valid_data)
    cal_correct = (cal_pred == cal_true).astype(int)
    n_cal = len(cal_probs)
    del model
    torch.cuda.empty_cache()

    with open(f'phase_b_escalated_{city}.json') as f:
        esc = json.load(f)
    test_true = np.array(esc['test_true'])
    test_pred_cheap = np.array(esc['test_pred_cheap'])
    test_probs_cheap = np.array(esc['test_probs_cheap'])
    n = len(test_true)

    with open(AGENT_FILES[city]) as f:
        agent_data = json.load(f)
    agent_pred_by_idx, agent_conf_by_idx = {}, {}
    for rec in agent_data['predictions']:
        agent_pred_by_idx[rec['idx']] = rec['agent_pred']
        agent_conf_by_idx[rec['idx']] = rec['agent_confidence']

    with open(SAFETY_FLOOR_FILES[city]) as f:
        safety_floor = json.load(f)['tau']

    city_rows = []
    for frac in FRACTIONS:
        m = max(1, int(round(frac * n_cal)))
        seeds = [0] if frac >= 1.0 else list(range(N_SEEDS))
        seed_metrics = []
        for seed in seeds:
            if frac >= 1.0:
                idx = np.arange(n_cal)
            else:
                idx = np.random.RandomState(seed).choice(n_cal, size=m, replace=False)
            sub_probs, sub_correct = cal_probs[idx], cal_correct[idx]

            tau, diag = calibration.calibrate_threshold(sub_probs, sub_correct, DELTA, 0.1)
            accepted = test_probs_cheap >= tau if np.isfinite(tau) else np.zeros(n, dtype=bool)

            final_pred = np.zeros(n)
            n_agent_trusted = 0
            for i in range(n):
                if accepted[i]:
                    final_pred[i] = test_pred_cheap[i]
                else:
                    conf = agent_conf_by_idx.get(i)
                    if conf is not None and conf >= safety_floor:
                        final_pred[i] = agent_pred_by_idx[i]
                        n_agent_trusted += 1
                    else:
                        final_pred[i] = test_pred_cheap[i]

            p, r, f1 = prf1(final_pred, test_true)
            if accepted.sum() > 0:
                emp_risk = 1 - (test_pred_cheap[accepted] == test_true[accepted]).mean()
            else:
                emp_risk = float('nan')
            coverage = accepted.sum() / n
            seed_metrics.append(dict(
                tau=float(tau) if np.isfinite(tau) else None,
                coverage=coverage * 100, cascade_f1=f1 * 100,
                emp_risk_on_accepted=emp_risk * 100 if not np.isnan(emp_risk) else None,
                guarantee_held=bool(emp_risk <= DELTA) if not np.isnan(emp_risk) else True,
                n_agent_trusted=n_agent_trusted,
            ))

        def agg(key, skip_none=False):
            vals = [sm[key] for sm in seed_metrics if not (skip_none and sm[key] is None)]
            if not vals:
                return None, None
            return float(np.mean(vals)), float(np.std(vals))

        f1_mean, f1_std = agg('cascade_f1')
        cov_mean, cov_std = agg('coverage')
        risk_mean, risk_std = agg('emp_risk_on_accepted', skip_none=True)
        n_guarantee_held = sum(1 for sm in seed_metrics if sm['guarantee_held'])
        row = dict(fraction=frac, n_cal_used=m, n_seeds=len(seeds),
                   cascade_f1_mean=round(f1_mean, 2), cascade_f1_std=round(f1_std, 2),
                   coverage_mean=round(cov_mean, 1), coverage_std=round(cov_std, 1),
                   emp_risk_mean=round(risk_mean, 2) if risk_mean is not None else None,
                   emp_risk_std=round(risk_std, 2) if risk_std is not None else None,
                   guarantee_held_frac=round(n_guarantee_held / len(seeds), 2))
        city_rows.append(row)
        print(f'  frac={frac:<4} n_cal={m:<5} F1={row["cascade_f1_mean"]:>6.2f}±{row["cascade_f1_std"]:<5.2f}  '
              f'cov={row["coverage_mean"]:>5.1f}%±{row["coverage_std"]:<4.1f}  '
              f'risk={row["emp_risk_mean"]}  guarantee_held={n_guarantee_held}/{len(seeds)}')
    results[city] = city_rows

out_path = 'results/calibration_sample_efficiency_results.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f'\nWrote {out_path}')

"""Parameter sensitivity: sweep the agent-tier safety floor's target_risk
(fixed at 15% everywhere else in this paper), holding the cheap-tier gate's
target_risk fixed at the deployed 5%. Needs one fresh scoring pass over
each city's calibration_split.json (the agent's own held-out calibration
data, never trained on) -- real GPU/model-loading cost, unlike the two
free sweeps (§6.2.4, §6.2.5), but no new training and reuses cached
test-set predictions for the final cascade-F1 computation.

Usage: python safety_floor_sweep.py --city sin --device cuda:0
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt, LETTER_TO_RELATION
import calibration

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
parser.add_argument('--device', type=str, default='cuda:0')
hp = parser.parse_args()

CHEAP_TARGET_RISK = 0.05
DELTA_CONF = 0.1
SAFETY_TARGET_RISKS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

adapter_dir = f'phase_b_lora_adapter_7b_v7_heldout_{hp.city}'
calibration_split = f'{adapter_dir}_calibration_split.json'

with open(calibration_split) as f:
    cal_data = json.load(f)
rows = cal_data['rows']
print(f'Loaded {len(rows)} calibration examples for {hp.city}')

tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct')
base = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-7B-Instruct', dtype=torch.float16, device_map=hp.device)
model = PeftModel.from_pretrained(base, adapter_dir)
model.eval()

letters = list(LETTER_TO_RELATION.keys())
letter_ids = {}
for letter in letters:
    for cand in [letter, ' ' + letter]:
        enc = tok.encode(cand, add_special_tokens=False)
        if len(enc) == 1:
            letter_ids[letter] = enc[0]
            break

confidences, corrects = [], []
for i, row in enumerate(rows, 1):
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': build_prompt(row)}]
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(hp.device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :]
    restricted = torch.stack([logits[letter_ids[l]] for l in letters])
    probs = torch.softmax(restricted.float(), dim=0)
    probs_d = {l: float(p) for l, p in zip(letters, probs)}
    pred_letter = max(probs_d, key=probs_d.get)
    pred = LETTER_TO_RELATION[pred_letter]
    confidences.append(probs_d[pred_letter])
    corrects.append(1 if pred == row['true_label'] else 0)
    if i % 200 == 0 or i == len(rows):
        print(f'[{i}/{len(rows)}]')

del model, base
torch.cuda.empty_cache()

agent_cal_path = f'results/agent_cal_{hp.city}.json'
with open(agent_cal_path, 'w') as f:
    json.dump({'confidences': confidences, 'corrects': corrects}, f)
print(f'Saved agent calibration scores to {agent_cal_path} -- phase 1 (grace_agent env) done, '
      f'run phase 2 (grace38 env) separately')



def run_inference(m, data, b_s=32, device='cuda'):
    x_tensor, d_tensor, y_tensor, ids = [data[i] for i in range(len(data))]
    attention_mask = torch.tensor(np.where(x_tensor != 0, 1, 0))
    m.eval()
    y_pred, y_probs = np.array([]), np.array([])
    i = 0
    while i < x_tensor.shape[0]:
        end = min(i + b_s, x_tensor.shape[0])
        x, d, att_mask = x_tensor[i:end], d_tensor[i:end], attention_mask[i:end]
        y_p = m(x, d, att_mask, training=False)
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


with open('saved_models/kgc_model_%s.pkl' % hp.city, 'rb') as f:
    cheap_model = pickle.load(f)
cheap_model.device = hp.device
cheap_model = cheap_model.to(hp.device)
valid_path = config.path_prefix + config.kgc_path + hp.city + '/valid' + config.path_suffix
valid_data = prepare_dataset(valid_path)
cheap_cal_pred, cheap_cal_probs, cheap_cal_true = run_inference(cheap_model, valid_data, device=hp.device)
cheap_cal_correct = (cheap_cal_pred == cheap_cal_true).astype(int)
cheap_tau, _ = calibration.calibrate_threshold(cheap_cal_probs, cheap_cal_correct, CHEAP_TARGET_RISK, DELTA_CONF)
del cheap_model
torch.cuda.empty_cache()

with open(f'phase_b_escalated_{hp.city}.json') as f:
    esc = json.load(f)
test_true = np.array(esc['test_true'])
test_pred_cheap = np.array(esc['test_pred_cheap'])
test_probs_cheap = np.array(esc['test_probs_cheap'])
n = len(test_true)
accepted = test_probs_cheap >= cheap_tau if np.isfinite(cheap_tau) else np.zeros(n, dtype=bool)

agent_file = 'phase_b_agent_fullset_%s.json' % hp.city if hp.city != 'mel' else 'phase_b_agent_v7_mel.json'
with open(agent_file) as f:
    agent_data = json.load(f)
agent_pred_by_idx = {r['idx']: r['agent_pred'] for r in agent_data['predictions']}
agent_conf_by_idx = {r['idx']: r['agent_confidence'] for r in agent_data['predictions']}

results = []
confidences_arr = np.array(confidences)
corrects_arr = np.array(corrects)
for target_risk in SAFETY_TARGET_RISKS:
    safety_tau, _ = calibration.calibrate_threshold(confidences_arr, corrects_arr, target_risk, DELTA_CONF)
    final_pred = np.zeros(n)
    n_agent_trusted = 0
    for i in range(n):
        if accepted[i]:
            final_pred[i] = test_pred_cheap[i]
        else:
            conf = agent_conf_by_idx.get(i)
            if conf is not None and np.isfinite(safety_tau) and conf >= safety_tau:
                final_pred[i] = agent_pred_by_idx[i]
                n_agent_trusted += 1
            else:
                final_pred[i] = test_pred_cheap[i]
    p, r, f1 = prf1(final_pred, test_true)
    print(f'safety_target_risk={target_risk}: safety_tau={safety_tau}, n_agent_trusted={n_agent_trusted}/{n-int(accepted.sum())}, cascade_F1={f1*100:.2f}')
    results.append(dict(city=hp.city, safety_target_risk=target_risk,
                         safety_tau=float(safety_tau) if np.isfinite(safety_tau) else None,
                         n_agent_trusted=n_agent_trusted, cascade_f1=round(f1*100, 2)))

out_path = f'results/safety_floor_sweep_{hp.city}.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f'Wrote {out_path}')

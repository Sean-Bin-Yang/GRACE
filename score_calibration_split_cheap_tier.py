"""Scores each model family's calibration_split.json rows with the CHEAP
TIER (per-source-city BERT model), producing the cheap_pred needed for
relation_gate.should_deploy_relation_gate's Level-2 veto -- which the
per-example agent scoring (score_calibration_split_per_example.py) doesn't
have, since the original calibration_split.json only has raw text rows.

Rows are grouped by their own 'city' field (the row's SOURCE city, which
may differ from the held-out TARGET city the adapter was trained for --
finetune_agent.py builds each calibration split from a MIX of the non-held-
out source cities) and scored with that source city's own cheap-tier
model, matching how the cheap tier is a per-city model everywhere else in
this codebase.

Run under grace38 env (needs torch/BERT, not the LLM agent stack).

Usage: python score_calibration_split_cheap_tier.py --adapter_dir phase_b_lora_adapter_qwen3b_heldout_sin
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import pickle

import numpy as np
import torch
from transformers import BertTokenizer

import config
from functions import compute_dist, norm_d

parser = argparse.ArgumentParser()
parser.add_argument('--adapter_dir', type=str, required=True)
parser.add_argument('--calibration_split', type=str, default=None)
parser.add_argument('--valid_scored', type=str, default=None,
                     help='the score_calibration_split_per_example.py output to merge cheap_pred into')
parser.add_argument('--device', type=str, default='cpu')
parser.add_argument('--max_seq_len', type=int, default=128)
hp = parser.parse_args()

calibration_split = hp.calibration_split or (hp.adapter_dir + '_calibration_split.json')
valid_scored_path = hp.valid_scored or (hp.adapter_dir + '_valid_scored.json')

with open(calibration_split) as f:
    cal_data = json.load(f)
rows = cal_data['rows']
with open(valid_scored_path) as f:
    scored = json.load(f)
predictions = scored['predictions']
assert len(predictions) == len(rows), \
    f'row count mismatch: {len(rows)} calibration rows vs {len(predictions)} scored predictions'

tokenizer = BertTokenizer.from_pretrained(config.model_names[config.default_model])

by_city = {}
for i, row in enumerate(rows):
    by_city.setdefault(row['city'], []).append(i)

print(f'{len(rows)} rows, source cities: {[(c, len(idx)) for c, idx in by_city.items()]}')

cheap_preds = [None] * len(rows)
cheap_probs = [None] * len(rows)

for city, idxs in by_city.items():
    model_path = f'saved_models/kgc_model_{city}.pkl'
    print(f'Loading cheap-tier model for {city} ({len(idxs)} rows) from {model_path} ...')
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    model.device = hp.device
    model = model.to(hp.device)
    model.eval()

    data_x, data_d = [], []
    for i in idxs:
        row = rows[i]
        d = compute_dist(float(row['lat_h']), float(row['lon_h']), float(row['lat_t']), float(row['lon_t']))
        try:
            d = int(d)
        except ValueError:
            d = config.error_d
        d = norm_d(d)

        x = tokenizer.tokenize('[CLS] ' + row['text_h'] + ' [SEP] ' + row['text_t'] + ' [SEP]')
        if len(x) < hp.max_seq_len:
            x = x + ['[PAD]'] * (hp.max_seq_len - len(x))
        else:
            x = x[:hp.max_seq_len]
        data_x.append(tokenizer.convert_tokens_to_ids(x))
        data_d.append(d)

    x_tensor = torch.tensor(data_x)
    d_tensor = torch.tensor(data_d)
    attention_mask = torch.tensor(np.where(x_tensor != 0, 1, 0))

    with torch.no_grad():
        y_p = model(x_tensor, d_tensor, attention_mask, training=False)
    y_prob = np.exp(np.max(y_p.detach().numpy(), 1))
    y_pred = torch.argmax(y_p, 1).detach().numpy()

    for local_j, i in enumerate(idxs):
        cheap_preds[i] = int(y_pred[local_j])
        cheap_probs[i] = float(y_prob[local_j])

assert all(p is not None for p in cheap_preds), 'some rows never got a cheap_pred'

for i, pred in enumerate(predictions):
    pred['cheap_pred'] = cheap_preds[i]
    pred['cheap_prob'] = cheap_probs[i]

with open(valid_scored_path, 'w') as f:
    json.dump(scored, f)
print(f'Updated {valid_scored_path} with cheap_pred/cheap_prob for all {len(predictions)} rows')

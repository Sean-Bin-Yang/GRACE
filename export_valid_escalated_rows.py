"""Builds text-featured rows for the ESCALATED subset of a city's own VALID
split (not test) -- needed to compute a legitimate, non-test-leaking
cheap-agent agreement signal per target city, usable as a deployment-time
meta-gate ("should this city trust the agent tier at all") without ever
touching test labels.

Usage: python export_valid_escalated_rows.py --city sin
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import sys

import pandas as pd

from functions import textualize

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
hp = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
val = json.load(open(f'{BASE}/phase_c_valid_preds_{hp.city}.json'))
exp = json.load(open(f'{BASE}/phase_b_escalated_{hp.city}.json'))
tau = exp['tau']

valid_path = f'{BASE}/data/KGC/{hp.city}/valid.csv'
df = pd.read_csv(valid_path, index_col=0)
cols = df.columns
assert df.shape[0] == val['n_valid']

rows = []
for i in range(val['n_valid']):
    if val['valid_probs'][i] >= tau:
        continue  # accepted by cheap tier, not escalated
    row = df.iloc[i]
    id1, lat1, lon1, e1, id2, lat2, lon2, e2 = textualize(row, cols)
    rows.append({
        'idx': i, 'id_h': id1, 'id_t': id2,
        'text_h': e1, 'text_t': e2,
        'lat_h': lat1, 'lon_h': lon1, 'lat_t': lat2, 'lon_t': lon2,
        'true_label': val['valid_true'][i],
        'cheap_pred': val['valid_pred'][i],
        'cheap_prob': val['valid_probs'][i],
    })

out = {'city': hp.city, 'tau': tau, 'n_valid': val['n_valid'], 'n_escalated': len(rows), 'escalated': rows}
out_path = f'{BASE}/phase_c_valid_escalated_{hp.city}.json'
with open(out_path, 'w') as f:
    json.dump(out, f)
print(f'Wrote {out_path}: {len(rows)}/{val["n_valid"]} valid-split pairs escalated (tau={tau})')

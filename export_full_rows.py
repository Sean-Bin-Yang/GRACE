"""Builds a 'full test set' row list (text_h/text_t/lat/lon for EVERY test
pair, not just the escalated subset) by reusing the already-computed cheap-
tier predictions in phase_b_escalated_{city}.json plus the raw test.csv, so
no BERT re-inference is needed -- only text extraction (functions.textualize).

This unlocks two things that need agent-tier predictions on non-escalated
pairs too, which the original export only saved for the escalated subset:
  (a) an "escalate everything" cascade baseline
  (b) a BARGAIN-style calibration baseline, whose adaptive threshold search
      needs to sample the oracle (agent tier) across the full confidence
      range of the cheap tier's proxy score, not just below a fixed cutoff.

Usage: python export_full_rows.py --city sin
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import sys

import pandas as pd

import config
from functions import textualize

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
hp = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
with open(f'{BASE}/phase_b_escalated_{hp.city}.json') as f:
    exp = json.load(f)

test_path = f'{BASE}/data/KGC/{hp.city}/test.csv'
df = pd.read_csv(test_path, index_col=0)
cols = df.columns
assert df.shape[0] == exp['n_total'], 'row-count mismatch between test.csv and phase_b_escalated json'

rows = []
for i in range(exp['n_total']):
    this_row = df.iloc[i]
    id1, lat1, lon1, e1, id2, lat2, lon2, e2 = textualize(this_row, cols)
    rows.append({
        'idx': i,
        'id_h': exp['ids'][i][0], 'id_t': exp['ids'][i][1],
        'text_h': e1, 'text_t': e2,
        'lat_h': lat1, 'lon_h': lon1, 'lat_t': lat2, 'lon_t': lon2,
        'true_label': exp['test_true'][i],
        'cheap_pred': exp['test_pred_cheap'][i],
        'cheap_prob': exp['test_probs_cheap'][i],
        'accepted': exp['accepted'][i],
    })

out = {
    'city': hp.city,
    'n_total': exp['n_total'],
    'rows': rows,
}
out_path = f'{BASE}/phase_b_full_rows_{hp.city}.json'
with open(out_path, 'w') as f:
    json.dump(out, f)
print(f'Wrote {out_path}: {len(rows)} rows (full test set, all with text/lat/lon)')

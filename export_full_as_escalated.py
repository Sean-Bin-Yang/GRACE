"""GRACE-ZS agent-only variant: exports a city's ENTIRE test set in the same
JSON shape export_escalated.py produces for the escalated subset, so the
existing run_agent_tier_calibrated.py can run the zero-shot agent on every
pair -- no cheap tier, no escalation gate, no target-city labels used
anywhere (the agent adapter was fine-tuned only on the 3 OTHER cities).
Tests: does the already-zero-shot agent tier alone, unmixed with our own
weak zero-shot cheap tier, get closer to (or beat) GeoKGM's zero-shot
numbers on some or all cities? No new training -- reuses existing adapters.

Usage: python export_full_as_escalated.py --held_out sin
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import sys

import pandas as pd

from functions import textualize

parser = argparse.ArgumentParser()
parser.add_argument('--held_out', type=str, required=True)
hp = parser.parse_args()

test_path = f'data/KGC/{hp.held_out}/test.csv'
out_path = f'phase_b_escalated_agentonly_{hp.held_out}.json'

df = pd.read_csv(test_path, index_col=0)
cols = df.columns
n = df.shape[0]

# relation label -> int, matching config.relationships (NO_RELATIONSHIP:0, SAME_AS:1, INSIDE:2, SERVES:3)
RELATIONSHIPS = {'NO_RELATIONSHIP': 0, 'SAME_AS': 1, 'INSIDE': 2, 'SERVES': 3}

escalated_rows = []
test_true = []
ids = []
for i in range(n):
    this_row = df.iloc[i]
    id1, lat1, lon1, e1, id2, lat2, lon2, e2 = textualize(this_row, cols)
    true_label = int(this_row['relationship'])
    test_true.append(true_label)
    ids.append([id1, id2])
    escalated_rows.append({
        'idx': i,
        'id_h': id1, 'id_t': id2,
        'text_h': e1, 'text_t': e2,
        'lat_h': lat1, 'lon_h': lon1, 'lat_t': lat2, 'lon_t': lon2,
        'true_label': true_label,
        'cheap_pred': 0, 'cheap_prob': 0.0,  # unused -- agent-only, no cheap tier involved
    })

out = {
    'city': hp.held_out, 'mode': 'zero-shot, agent-only (no cheap tier, no escalation gate)',
    'n_total': n, 'n_accepted': 0, 'n_escalated': n,
    'test_true': test_true,
    'test_pred_cheap': [0] * n, 'test_probs_cheap': [0.0] * n,
    'accepted': [False] * n,
    'ids': ids,
    'escalated': escalated_rows,
}
with open(out_path, 'w') as f:
    json.dump(out, f)

print(f'Exported all {n}/{n} test pairs (agent-only, 100% escalated) to {out_path}')

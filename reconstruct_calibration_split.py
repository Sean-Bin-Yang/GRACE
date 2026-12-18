"""Reconstructs a finetune_agent.py calibration_split.json for an existing
adapter WITHOUT reloading the model -- replicates only the deterministic
seed+shuffle+split logic (finetune_agent.py lines ~106-126), matching the
same technique already used to recover the main backbones' splits after
the 2026-09-05 wipe. No GPU needed.

Usage: python reconstruct_calibration_split.py --held_out sin --seed 0 --out_dir adapters/phase_b_lora_adapter_qwen14b_heldout_sin
"""
import argparse
import json
import random

CITIES = ['sin', 'tor', 'sea', 'mel']

parser = argparse.ArgumentParser()
parser.add_argument('--held_out', type=str, required=True)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--calibration_frac', type=float, default=0.15)
parser.add_argument('--max_per_city', type=int, default=None)
parser.add_argument('--out_dir', type=str, required=True)
hp = parser.parse_args()

train_cities = [c for c in CITIES if c != hp.held_out]

random.seed(hp.seed)

rows = []
for city in train_cities:
    with open(f'phase_b_finetune_hard_{city}.json') as f:
        d = json.load(f)
    city_rows = d['hard']
    if hp.max_per_city and len(city_rows) > hp.max_per_city:
        city_rows = random.sample(city_rows, hp.max_per_city)
    print(f'  {city}: {len(city_rows)}/{len(d["hard"])} examples used')
    rows.extend(city_rows)
random.shuffle(rows)

n_cal = int(len(rows) * hp.calibration_frac)
calibration_rows, rows = rows[:n_cal], rows[n_cal:]
calibration_out = hp.out_dir + '_calibration_split.json'
with open(calibration_out, 'w') as f:
    json.dump({'train_cities': train_cities, 'rows': calibration_rows}, f)
print(f'Held out {len(calibration_rows)} examples as a calibration split -> {calibration_out}')
print(f'(would have trained on the remaining {len(rows)} examples from {train_cities})')

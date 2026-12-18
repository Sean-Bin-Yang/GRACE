"""Builds data/KGC/zs_excl_<held_out>/{train,valid,test}.csv for GRACE-ZS:
train/valid are the pooled concatenation of the OTHER 3 source cities'
train/valid splits; test is the held-out city's own (unmodified) test
split, since that's the actual zero-shot transfer target GeoKGM's own
protocol evaluates against. Pure CSV concatenation, no GPU needed.

Usage: python prepare_zs_pool.py
"""
import os
import shutil
import pandas as pd

CITIES = ['sin', 'tor', 'sea', 'mel']
BASE = os.path.dirname(os.path.abspath(__file__))
KGC = os.path.join(BASE, 'data', 'KGC')

for held_out in CITIES:
    sources = [c for c in CITIES if c != held_out]
    out_dir = os.path.join(KGC, f'zs_excl_{held_out}')
    os.makedirs(out_dir, exist_ok=True)

    for split in ['train', 'valid']:
        dfs = [pd.read_csv(os.path.join(KGC, c, f'{split}.csv'), index_col=0) for c in sources]
        pooled = pd.concat(dfs, ignore_index=True)
        pooled.to_csv(os.path.join(out_dir, f'{split}.csv'))
        print(f'zs_excl_{held_out}/{split}.csv: {len(pooled)} rows pooled from {sources}')

    shutil.copy(os.path.join(KGC, held_out, 'test.csv'), os.path.join(out_dir, 'test.csv'))
    print(f'zs_excl_{held_out}/test.csv: copied from {held_out} (unmodified, the actual zero-shot target)')

print('done')

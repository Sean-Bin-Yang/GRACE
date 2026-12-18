"""One-time data prep for train_datasize.py's in-domain data-size robustness
ablation: builds data/KGC/datasize_<city>_<frac>/{train,valid,test}.csv for
frac in {20,40,60,80}, valid/test copied unchanged, train.csv truncated to
the first frac% of its rows (deterministic, no shuffling -- train_datasize.py
itself exposes no --seed, so this is the only reproducible convention
consistent with that).

NOTE: the original directory-prep step was not among the recovered files
(likely a one-off command never run through Claude Code's Write/Edit tool,
so it left no file-history trace) -- this is a faithful reconstruction of
what train_datasize.py's own docstring and usage clearly require, not a
recovered original.

Usage: python prepare_datasize_dirs.py
"""
import os
import shutil

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
CITIES = ['sin', 'tor', 'sea', 'mel']
FRACS = [20, 40, 60, 80]

for city in CITIES:
    src_dir = os.path.join(REPO_ROOT, 'data', 'KGC', city)
    train_df = pd.read_csv(os.path.join(src_dir, 'train.csv'), index_col=0)
    n_total = len(train_df)
    for frac in FRACS:
        dst_dir = os.path.join(REPO_ROOT, 'data', 'KGC', f'datasize_{city}_{frac}')
        os.makedirs(dst_dir, exist_ok=True)
        n_keep = int(round(n_total * frac / 100.0))
        train_df.iloc[:n_keep].to_csv(os.path.join(dst_dir, 'train.csv'))
        shutil.copy(os.path.join(src_dir, 'valid.csv'), os.path.join(dst_dir, 'valid.csv'))
        shutil.copy(os.path.join(src_dir, 'test.csv'), os.path.join(dst_dir, 'test.csv'))
        print(f'{city} @ {frac}%: {n_keep}/{n_total} train rows -> {dst_dir}')

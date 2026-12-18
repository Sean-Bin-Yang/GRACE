"""In-domain training-data-size robustness ablation (GeoKGM Fig 7-style, but
in-domain, no cross-city zero-shot -- explicitly NOT reopening the closed
zero-shot line of work). Trains the cheap tier on a fraction of a city's own
train.csv, keeping valid/test fixed to the real splits.

Usage: python train_datasize.py --city sin --frac 20 --device cuda
       (frac=100 trains on the original, unsubsetted data/KGC/<city>/)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import sys

import config

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
parser.add_argument('--frac', type=int, required=True, choices=[20, 40, 60, 80, 100])
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--n_epochs', type=int, default=10)
parser.add_argument('--lr', type=float, default=3e-5)
parser.add_argument('--batch_size', type=int, default=32)
hp_cli = parser.parse_args()

city_dir = hp_cli.city if hp_cli.frac == 100 else f'datasize_{hp_cli.city}_{hp_cli.frac}'
config.save_path_kgc = f'saved_models/kgc_model_datasize_{hp_cli.city}_{hp_cli.frac}.pkl'

from train import train_model


class HP:
    city = city_dir
    lm = 'bert'
    lr = hp_cli.lr
    n_epochs = hp_cli.n_epochs
    batch_size = hp_cli.batch_size
    max_len = 128
    device = hp_cli.device
    finetuning = True
    do_extend = False
    do_repair = False
    do_consistency = False
    save_model = True


print(f'Training cheap tier on {hp_cli.city} @ {hp_cli.frac}% of train.csv (dir={city_dir}), '
      f'saving to {config.save_path_kgc}')
train_model(HP())

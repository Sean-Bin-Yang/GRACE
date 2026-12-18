"""Trains the cheap-tier architecture (BERT encoder) on the POOLED
train split of 3 source cities (excluding the held-out target), for a true
zero-shot cross-city cheap tier -- part of GRACE-ZS, the zero-shot variant
of GRACE built to compare fairly against GeoKGM's own zero-shot protocol.
Uses data/KGC/zs_excl_<held_out>/{train,valid}.csv (already pooled).
Redirects save path at runtime; never touches the original per-city checkpoints.

Usage: python train_cheaptier_zeroshot.py --held_out sin --device cuda:0
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import sys

import config

parser = argparse.ArgumentParser()
parser.add_argument('--held_out', type=str, required=True)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--n_epochs', type=int, default=10)
parser.add_argument('--lr', type=float, default=3e-5)
parser.add_argument('--batch_size', type=int, default=32)
hp_cli = parser.parse_args()

config.save_path_kgc = f'saved_models/kgc_model_zs_excl_{hp_cli.held_out}.pkl'

from train import train_model


class HP:
    city = f'zs_excl_{hp_cli.held_out}'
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


print(f'Training zero-shot cheap tier (pooled 3-source, excl. {hp_cli.held_out}), saving to {config.save_path_kgc}')
train_model(HP())

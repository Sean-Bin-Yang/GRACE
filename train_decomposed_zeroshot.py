"""Task-decomposition zero-shot experiment: tests whether splitting the 4-way
relation classification into two sub-tasks -- (1) same_as vs not (binary,
hypothesized city-invariant since it's driven mainly by name similarity),
then (2) inside/serves/no_relationship (3-way, hypothesized more
city-specific/harder to transfer) on the non-same_as subset -- generalizes
better zero-shot across cities than the monolithic 4-way BERT-ZS baseline
(already measured: 63.25 avg F1 across the 12 source->target pairs).
Inspired by Chatty-KG's multi-agent task-decomposition architecture (see
paper draft related work) -- reusing the cheap tier's BERT+distance-attention
architecture unchanged, just varying n_relationships and the label mapping.

Usage: python train_decomposed_zeroshot.py --held_out sin --stage 1 --device cuda
       python train_decomposed_zeroshot.py --held_out sin --stage 2 --device cuda
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import sys

import config

parser = argparse.ArgumentParser()
parser.add_argument('--held_out', type=str, required=True)
parser.add_argument('--stage', type=int, required=True, choices=[1, 2])
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--n_epochs', type=int, default=10)
parser.add_argument('--lr', type=float, default=3e-5)
parser.add_argument('--batch_size', type=int, default=32)
hp_cli = parser.parse_args()

config.n_relationships = 2 if hp_cli.stage == 1 else 3
config.save_path_kgc = f'saved_models/kgc_model_zs_stage{hp_cli.stage}_excl_{hp_cli.held_out}.pkl'

from train import train_model


class HP:
    city = f'zs_stage{hp_cli.stage}_excl_{hp_cli.held_out}'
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


print(f'Training zero-shot stage-{hp_cli.stage} cheap tier (n_relationships={config.n_relationships}, '
      f'pooled 3-source excl. {hp_cli.held_out}), saving to {config.save_path_kgc}')
train_model(HP())

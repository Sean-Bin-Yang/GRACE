"""Safe wrapper: trains the cheap-tier architecture with GeoLM (Li et al.,
EMNLP 2023, geo-pretrained BERT) swapped in as the text encoder instead of
plain bert-base-uncased, per city -- an ablation testing whether geospatially
grounded pretraining helps over generic BERT pretraining for this exact task.
Redirects the save path at runtime (NOT editing config.py) so the original
four saved_models/kgc_model_{city}.pkl files this whole paper depends on are
never touched.

Usage: python train_geolm_wrapper.py --city sin --device cuda:0
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import sys

import config

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--n_epochs', type=int, default=10)
parser.add_argument('--lr', type=float, default=3e-5)
parser.add_argument('--batch_size', type=int, default=32)
hp_cli = parser.parse_args()

config.save_path_kgc = f'saved_models/kgc_model_geolm_{hp_cli.city}.pkl'

from train import train_model


class HP:
    city = hp_cli.city
    lm = 'geolm'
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


print(f'Training cheap-tier architecture + GeoLM encoder on {hp_cli.city}, saving to {config.save_path_kgc}')
train_model(HP())

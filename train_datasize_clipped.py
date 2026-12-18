"""Same as train_datasize.py but with gradient clipping added (max_norm=1.0,
standard practice, absent from GTMiner's own unmodified train() in
model_functions.py) -- used ONLY for the two (city, frac) cells that
diverged repeatedly (5-6x) under GTMiner's original recipe across multiple
random seeds, LR settings, and re-samples: tor-80, sea-40. This is flagged
as a documented deviation for exactly these cells, not a silent swap.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pickle

import config

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
parser.add_argument('--frac', type=int, required=True)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--n_epochs', type=int, default=10)
parser.add_argument('--lr', type=float, default=3e-5)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--max_norm', type=float, default=1.0)
hp = parser.parse_args()

city_dir = hp.city if hp.frac == 100 else f'datasize_{hp.city}_{hp.frac}'
save_path = f'saved_models/kgc_model_datasize_{hp.city}_{hp.frac}.pkl'

from models import GRACE
from model_functions import prepare_dataset, validate

train_path = config.path_prefix + config.kgc_path + city_dir + '/train' + config.path_suffix
valid_path = config.path_prefix + config.kgc_path + city_dir + '/valid' + config.path_suffix
test_path = config.path_prefix + config.kgc_path + city_dir + '/test' + config.path_suffix

train_data = prepare_dataset(train_path)
valid_data = prepare_dataset(valid_path)
test_data = prepare_dataset(test_path)

model = GRACE(device=hp.device, finetuning=True, lm='bert', n_relationships=config.n_relationships)
model = model.to(hp.device)

train_x_tensor, train_d_tensor, train_y_tensor, _ = [train_data[i] for i in range(len(train_data))]
attention_mask = torch.tensor(np.where(train_x_tensor != 0, 1, 0))

opt = optim.Adam(params=model.parameters(), lr=hp.lr)
criterion = nn.NLLLoss()
best_f1 = 0
b_s = hp.batch_size

print(f'Training (gradient-clipped, max_norm={hp.max_norm}) on {hp.city} @ {hp.frac}%, saving to {save_path}')

for epoch in range(hp.n_epochs):
    model.train()
    print(f'\n==========  EPOCH: {epoch + 1}  ==========\n')
    i, step = 0, 1
    while i < train_x_tensor.shape[0]:
        model.zero_grad()
        end = min(i + b_s, train_x_tensor.shape[0])
        y = train_y_tensor[i:end].view(-1).to(hp.device)
        x, d, att_mask = train_x_tensor[i:end], train_d_tensor[i:end], attention_mask[i:end]

        pred = model(x, d, att_mask)
        loss = criterion(pred, y)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), hp.max_norm)
        opt.step()

        loss_val = loss.cpu().detach().numpy() if hp.device.startswith('cuda') else loss.item()
        print(f'Step: {step} Loss: {loss_val} GradNorm: {float(grad_norm):.3f}')
        step += 1
        i += b_s

    print(f'\n==========  Validation Epoch: {epoch + 1}  ==========\n')
    valid_f1 = validate(model, valid_data, b_s, hp.device, False, False)
    print(f'\n==========  Test Epoch: {epoch + 1}  ==========\n')
    _ = validate(model, test_data, b_s, hp.device, False, False)

    if valid_f1 > best_f1:
        best_f1 = valid_f1
        pickle.dump(model, open(save_path, 'wb'))

print(f'Done. Best valid F1: {best_f1}')

"""Baseline: a classic KG-embedding method (TransE, Bordes et al. 2013) --
no text, no LLM, no BERT, just structural embeddings h + r ~= t fit on the
train split's positive (SAME_AS/INSIDE/SERVES) triples, adapted to this
paper's 4-way classification task: score every candidate pair against each
of the 3 relation embeddings plus a calibrated "no_relationship" margin
threshold (fit on train), predict the best-scoring option.

Trains fast (small graphs, a few thousand entities) via plain PyTorch,
CPU is fine. Usage: python transe_baseline.py --city sin
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import sys
import random

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import consistency

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
parser.add_argument('--dim', type=int, default=50)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--lr', type=float, default=0.01)
parser.add_argument('--margin', type=float, default=1.0)
parser.add_argument('--seed', type=int, default=0)
hp = parser.parse_args()

random.seed(hp.seed)
torch.manual_seed(hp.seed)

REL_NAMES = {0: 'NO_RELATIONSHIP', 1: 'SAME_AS', 2: 'INSIDE', 3: 'SERVES'}


def load_split(city, split):
    path = f'data/KGC/{city}/{split}.csv'
    df = pd.read_csv(path, index_col=0)
    rows = list(zip(df['h_id'], df['t_id'], df['relationship']))
    return rows


train_rows = load_split(hp.city, 'train')
test_rows = load_split(hp.city, 'test')

entities = sorted(set([h for h, t, r in train_rows + test_rows] + [t for h, t, r in train_rows + test_rows]))
ent2idx = {e: i for i, e in enumerate(entities)}
n_ent = len(entities)
n_rel = 3  # SAME_AS, INSIDE, SERVES (skip NO_RELATIONSHIP -- not a real edge to embed)
rel_offset = 1  # relationship codes 1,2,3 map to rel indices 0,1,2

pos_triples = [(ent2idx[h], r - rel_offset, ent2idx[t]) for h, t, r in train_rows if r > 0]
print(f'{hp.city}: {n_ent} entities, {len(pos_triples)} positive train triples')

ent_emb = nn.Embedding(n_ent, hp.dim)
rel_emb = nn.Embedding(n_rel, hp.dim)
nn.init.xavier_uniform_(ent_emb.weight)
nn.init.xavier_uniform_(rel_emb.weight)
opt = torch.optim.Adam(list(ent_emb.parameters()) + list(rel_emb.parameters()), lr=hp.lr)

pos_h = torch.tensor([t[0] for t in pos_triples])
pos_r = torch.tensor([t[1] for t in pos_triples])
pos_t = torch.tensor([t[2] for t in pos_triples])

for epoch in range(hp.epochs):
    with torch.no_grad():
        ent_emb.weight.data = F.normalize(ent_emb.weight.data, p=2, dim=1)
    neg_t = torch.randint(0, n_ent, pos_t.shape)  # corrupt tail (simple negative sampling)
    pos_score = torch.norm(ent_emb(pos_h) + rel_emb(pos_r) - ent_emb(pos_t), p=2, dim=1)
    neg_score = torch.norm(ent_emb(pos_h) + rel_emb(pos_r) - ent_emb(neg_t), p=2, dim=1)
    loss = F.relu(hp.margin + pos_score - neg_score).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if (epoch + 1) % 25 == 0:
        print(f'  epoch {epoch+1}/{hp.epochs} loss={loss.item():.4f}')

# calibrate the no_relationship distance threshold to maximize F1 on the VALID split
# (fair shot for TransE: pick the best-possible operating point, not an arbitrary percentile)
valid_rows = load_split(hp.city, 'valid')


def prf1(y_pred, y_true):
    tot_p = true_p = pred_p = 0
    for i in range(len(y_pred)):
        if y_true[i] > 0:
            tot_p += 1
            if y_pred[i] == y_true[i]:
                true_p += 1
        if y_pred[i] > 0:
            pred_p += 1
    prec = rec = f1 = 0.0
    if tot_p and pred_p:
        rec = true_p / tot_p
        prec = true_p / pred_p
        if rec > 0 or prec > 0:
            f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


with torch.no_grad():
    valid_true, valid_min_dist, valid_best_ri = [], [], []
    for h, t, r in valid_rows:
        valid_true.append(r)
        if h not in ent2idx or t not in ent2idx:
            valid_min_dist.append(float('inf'))
            valid_best_ri.append(0)
            continue
        hi, ti = ent2idx[h], ent2idx[t]
        dists = [torch.norm(ent_emb.weight[hi] + rel_emb.weight[ri] - ent_emb.weight[ti], p=2).item() for ri in range(n_rel)]
        best_ri = min(range(n_rel), key=lambda i: dists[i])
        valid_min_dist.append(dists[best_ri])
        valid_best_ri.append(best_ri)

candidate_thresholds = sorted(set(round(d, 3) for d in valid_min_dist if d != float('inf')))
best_threshold, best_f1 = 0.0, -1.0
for cand in candidate_thresholds:
    preds = [(valid_best_ri[i] + rel_offset) if valid_min_dist[i] <= cand else 0 for i in range(len(valid_true))]
    _, _, f1 = prf1(preds, valid_true)
    if f1 > best_f1:
        best_f1, best_threshold = f1, cand
threshold = best_threshold
print(f'no_relationship distance threshold (F1-optimal on valid split, valid F1={best_f1*100:.2f}): {threshold:.4f}')

y_pred, y_true, y_conf, ids = [], [], [], []
with torch.no_grad():
    for h, t, r in test_rows:
        y_true.append(r)
        ids.append((h, t))
        if h not in ent2idx or t not in ent2idx:
            y_pred.append(0)
            y_conf.append(0.5)
            continue
        hi, ti = ent2idx[h], ent2idx[t]
        dists = [torch.norm(ent_emb.weight[hi] + rel_emb.weight[ri] - ent_emb.weight[ti], p=2).item() for ri in range(n_rel)]
        best_ri = min(range(n_rel), key=lambda i: dists[i])
        if dists[best_ri] > threshold:
            y_pred.append(0)
        else:
            y_pred.append(best_ri + rel_offset)
        y_conf.append(1.0 / (1.0 + dists[best_ri]))


def prf1(y_pred, y_true):
    tot_p = true_p = pred_p = 0
    for i in range(len(y_pred)):
        if y_true[i] > 0:
            tot_p += 1
            if y_pred[i] == y_true[i]:
                true_p += 1
        if y_pred[i] > 0:
            pred_p += 1
    prec = rec = f1 = 0.0
    if tot_p and pred_p:
        rec = true_p / tot_p
        prec = true_p / pred_p
        if rec > 0 or prec > 0:
            f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


p, r, f1 = prf1(y_pred, y_true)
print(f'{hp.city}: TransE-only, no consistency solve: P={p*100:.2f} R={r*100:.2f} F1={f1*100:.2f}')

y_pred_cs = list(y_pred)
consistency.solve(y_pred_cs, list(y_conf), ids)
p, r, f1 = prf1(y_pred_cs, y_true)
print(f'{hp.city}: TransE + consistency solve: P={p*100:.2f} R={r*100:.2f} F1={f1*100:.2f}')

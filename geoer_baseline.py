"""Trains and evaluates Geo-ER (Balsebre, Yao, Cong, Hai, WWW 2022) on
the 4-relation classification benchmark, adapted from the
official implementation (github.com/PasqualeTurin/Geo-ER) per the benchmark's own
Table 5 description: same architecture (BERT text encoder + distance
embedding + neighborhood attention), final layer widened from 2 classes
(match/no-match) to 4 (GRACE's relation vocabulary). Neighbor data must
already exist (geoer_neighbors.py --city <city>).

Usage: python geoer_baseline.py --city sin --device cuda --save_model
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
import torch
from torch import optim
from transformers import BertTokenizer
from sklearn.metrics import f1_score, precision_score, recall_score

import config
import functions
from geoer_model import GeoER

MAX_SEQ_LEN = 128


def load_split(city, split):
    df = pd.read_csv(f"data/KGC/{city}/{split}.csv", index_col=0)
    cols = df.columns
    with open(f"geoer_neighbors_{city}/{split}.json") as f:
        neigh = json.load(f)
    assert len(neigh) == len(df), f"{split}: {len(neigh)} neighbor entries vs {len(df)} rows"

    texts_h, texts_t, dists, labels = [], [], [], []
    for i in range(df.shape[0]):
        row = df.iloc[i]
        id_h, lat_h, lon_h, text_h, id_t, lat_t, lon_t, text_t = functions.textualize(row, cols)
        d = functions.compute_dist(lat_h, lon_h, lat_t, lon_t)
        try:
            d = float(d)
        except (ValueError, TypeError):
            d = config.error_d
        texts_h.append(text_h)
        texts_t.append(text_t)
        dists.append(d)
        labels.append(int(row["relationship"]))
    return texts_h, texts_t, dists, labels, neigh


def encode_batch(tokenizer, texts_h, texts_t):
    ids, masks = [], []
    for h, t in zip(texts_h, texts_t):
        toks = tokenizer.tokenize("[CLS] " + h + " [SEP] " + t + " [SEP]")
        toks = toks[:MAX_SEQ_LEN]
        pad = MAX_SEQ_LEN - len(toks)
        att = [1] * len(toks) + [0] * pad
        toks = toks + ["[PAD]"] * pad
        ids.append(tokenizer.convert_tokens_to_ids(toks))
        masks.append(att)
    return torch.tensor(ids), torch.tensor(masks)


def run_epoch(model, tokenizer, texts_h, texts_t, dists, labels, neigh, batch_size, device,
              optimizer=None, training=False):
    n = len(labels)
    order = np.random.permutation(n) if training else np.arange(n)
    total_loss = 0.0
    all_pred, all_true = [], []
    criterion = torch.nn.NLLLoss()

    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        bh = [texts_h[i] for i in idx]
        bt = [texts_t[i] for i in idx]
        bd = torch.tensor([dists[i] for i in idx])
        by = torch.tensor([labels[i] for i in idx]).to(device)
        bn = [neigh[i] for i in idx]

        ids, masks = encode_batch(tokenizer, bh, bt)

        if training:
            optimizer.zero_grad()
            out = model(ids, masks, bd, bn, tokenizer, training=True)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                out = model(ids, masks, bd, bn, tokenizer, training=False)
                loss = criterion(out, by)

        total_loss += loss.item() * len(idx)
        pred = out.argmax(dim=1).detach().cpu().numpy()
        all_pred.extend(pred.tolist())
        all_true.extend(by.cpu().numpy().tolist())

    p = precision_score(all_true, all_pred, average="micro", labels=[1, 2, 3], zero_division=0) * 100
    r = recall_score(all_true, all_pred, average="micro", labels=[1, 2, 3], zero_division=0) * 100
    f1 = f1_score(all_true, all_pred, average="micro", labels=[1, 2, 3], zero_division=0) * 100
    return total_loss / n, p, r, f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--save_model", action="store_true")
    parser.add_argument("--seed", type=int, default=None,
                        help="opt-in RNG seed (multi-seed runs); default unseeded as before")
    hp = parser.parse_args()
    if hp.seed is not None:
        import random
        random.seed(hp.seed); np.random.seed(hp.seed); torch.manual_seed(hp.seed); torch.cuda.manual_seed_all(hp.seed)

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = GeoER(device=hp.device, finetuning=True, n_relationships=config.n_relationships)
    model = model.to(hp.device)
    optimizer = optim.Adam(model.parameters(), lr=hp.lr)

    print(f"Loading {hp.city} splits + neighbor data ...")
    train_h, train_t, train_d, train_y, train_n = load_split(hp.city, "train")
    valid_h, valid_t, valid_d, valid_y, valid_n = load_split(hp.city, "valid")
    test_h, test_t, test_d, test_y, test_n = load_split(hp.city, "test")
    print(f"  train={len(train_y)}  valid={len(valid_y)}  test={len(test_y)}")

    best_f1 = -1
    best_test = None
    save_path = f"saved_models/geoer_model_{hp.city}.pkl"

    for epoch in range(hp.n_epochs):
        t0 = time.time()
        tr_loss, tr_p, tr_r, tr_f1 = run_epoch(
            model, tokenizer, train_h, train_t, train_d, train_y, train_n,
            hp.batch_size, hp.device, optimizer, training=True)
        va_loss, va_p, va_r, va_f1 = run_epoch(
            model, tokenizer, valid_h, valid_t, valid_d, valid_y, valid_n,
            hp.batch_size, hp.device, training=False)
        te_loss, te_p, te_r, te_f1 = run_epoch(
            model, tokenizer, test_h, test_t, test_d, test_y, test_n,
            hp.batch_size, hp.device, training=False)
        print(f"epoch {epoch+1}/{hp.n_epochs}  train_loss={tr_loss:.4f}  "
              f"valid P={va_p:.2f} R={va_r:.2f} F1={va_f1:.2f}  "
              f"test P={te_p:.2f} R={te_r:.2f} F1={te_f1:.2f}  "
              f"({time.time()-t0:.1f}s)", flush=True)
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_test = (te_p, te_r, te_f1)
            if hp.save_model:
                pickle.dump(model, open(save_path, "wb"))

    p, r, f1 = best_test
    print(f"\n=== Geo-ER on {hp.city}, best-valid-F1 checkpoint ===")
    print(f"Test: P={p:.2f}  R={r:.2f}  F1={f1:.2f}")

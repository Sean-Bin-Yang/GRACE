"""Baseline: a simple, non-learned-representation classifier using only the
two engineered features already used as 'tool outputs' elsewhere in this
paper (exact geo-distance, name-string similarity) -- no BERT, no LLM, no
learned text representation at all. Fits a lightweight multinomial logistic
regression on these 2 scalar features per city's train split, evaluates on
test. Answers: how far do simple geometric/string heuristics alone get,
without any learned representation of entity text?

Usage: python heuristic_baseline.py --city sin
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import sys
from math import radians, sin, cos, atan2, sqrt
from difflib import SequenceMatcher

import pandas as pd
from sklearn.linear_model import LogisticRegression

import config
from functions import textualize
import consistency

parser = argparse.ArgumentParser()
parser.add_argument('--city', type=str, required=True)
hp = parser.parse_args()


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6373.0
    lat1, lon1, lat2, lon2 = map(radians, (float(lat1), float(lon1), float(lat2), float(lon2)))
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c * 1000


def name_sim(text_h, text_t):
    def extract(t):
        # crude first-field extraction consistent with the rest of the pipeline's textualize() output style
        return t.split('COL')[0].strip() if 'COL' in t else t.strip()
    return SequenceMatcher(None, extract(text_h).lower(), extract(text_t).lower()).ratio()


def load_features(city, split):
    path = f'data/KGC/{city}/{split}.csv'
    df = pd.read_csv(path, index_col=0)
    cols = df.columns
    X, y, ids = [], [], []
    for i in range(len(df)):
        row = df.iloc[i]
        id1, lat1, lon1, e1, id2, lat2, lon2, e2 = textualize(row, cols)
        try:
            dist = haversine_m(lat1, lon1, lat2, lon2)
        except (ValueError, TypeError):
            dist = 99999.0
        sim = name_sim(e1, e2)
        X.append([dist, sim])
        y.append(int(row['relationship']))
        ids.append((id1, id2))
    return X, y, ids


print(f'Loading train/test features for {hp.city} (distance + name-similarity only) ...')
X_train, y_train, _ = load_features(hp.city, 'train')
X_test, y_test, ids_test = load_features(hp.city, 'test')

clf = LogisticRegression(max_iter=1000, multi_class='multinomial')
clf.fit(X_train, y_train)
y_prob_all = clf.predict_proba(X_test)
y_pred = clf.predict(X_test).tolist()
y_probs = [max(p) for p in y_prob_all]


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


p, r, f1 = prf1(y_pred, y_test)
print(f'{hp.city}: heuristic-only (distance+name-sim logistic regression), no consistency solve: P={p*100:.2f} R={r*100:.2f} F1={f1*100:.2f}')

y_pred_cs = list(y_pred)
consistency.solve(y_pred_cs, list(y_probs), ids_test)
p, r, f1 = prf1(y_pred_cs, y_test)
print(f'{hp.city}: heuristic-only + consistency solve: P={p*100:.2f} R={r*100:.2f} F1={f1*100:.2f}')

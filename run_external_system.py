"""Extends §6.3.1's external-system validation (UrbanKGent-7B, GraphJudge)
from sin/tor to sea/mel -- same plain zero-shot MCQ+logit-scoring protocol,
no contextual calibration, no fine-tuning, matching the original sin/tor runs.

Usage:
  python run_external_system.py --system urbankgent --city sea
  python run_external_system.py --system graphjudge --city mel
"""
import argparse
import json
import time
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ.setdefault('HF_HOME', 'hf_cache')

LETTER_TO_RELATION = {'A': 2, 'B': 1, 'C': 3, 'D': 0}
RELATIONS = ['no_relationship', 'same_as', 'inside', 'serves']

SYSTEM_PROMPT = (
    "You are a geospatial relation classifier for a knowledge-graph "
    "construction pipeline. You are given two point-of-interest database "
    "records plus two precomputed tool outputs: the exact distance between "
    "them and a name-similarity score. Choose the relationship from entity "
    "H (head) to entity T (tail):\n"
    "A. inside - H is physically located within T's premises (e.g. a shop inside a mall)\n"
    "B. same_as - H and T are two database records referring to the same real-world place (a high name-similarity score is strong evidence for this)\n"
    "C. serves - H provides a service to T (e.g. a parking lot, bus stop, or ATM attached to T) without being inside it\n"
    "D. no_relationship - none of the above apply\n"
    "A short distance alone does not imply inside/serves — many nearby entities are unrelated.\n"
    "Respond with exactly one letter: A, B, C, or D."
)

parser = argparse.ArgumentParser()
parser.add_argument('--system', choices=['urbankgent', 'graphjudge'], required=True)
parser.add_argument('--city', required=True)
parser.add_argument('--device', default='cuda:0')
hp = parser.parse_args()

with open(f'phase_b_escalated_{hp.city}.json') as f:
    esc = json.load(f)
rows = esc['escalated']
print(f'Loaded {len(rows)} escalated pairs for {hp.city}')

if hp.system == 'urbankgent':
    model_id = 'usail-hkust/UrbanKGent-7B'
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map=hp.device)
else:
    base_id = 'NousResearch/Llama-2-7b-hf'
    adapter_id = 'HaoyuHuang2/graphjudger'
    adapter_subfolder = 'llama2-7b-lora-genwiki-context'
    model_id = f'{base_id}+{adapter_id}/{adapter_subfolder}'
    tok = AutoTokenizer.from_pretrained(base_id)
    base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float16, device_map=hp.device)
    model = PeftModel.from_pretrained(base, adapter_id, subfolder=adapter_subfolder)
model.eval()

letters = list(LETTER_TO_RELATION.keys())
letter_ids = {}
for letter in letters:
    for cand in [letter, ' ' + letter]:
        enc = tok.encode(cand, add_special_tokens=False)
        if len(enc) == 1:
            letter_ids[letter] = enc[0]
            break
    else:
        letter_ids[letter] = tok.encode(letters[0], add_special_tokens=False)[-1]


def build_prompt(row):
    import math
    lat1, lon1, lat2, lon2 = float(row['lat_h']), float(row['lon_h']), float(row['lat_t']), float(row['lon_t'])
    R = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    dist = 2 * R * math.asin(min(1, math.sqrt(a)))
    import difflib
    name_h = row['text_h'].split('name VAL')[1].split('COL')[0].strip() if 'name VAL' in row['text_h'] else ''
    name_t = row['text_t'].split('name VAL')[1].split('COL')[0].strip() if 'name VAL' in row['text_t'] else ''
    sim = difflib.SequenceMatcher(None, name_h.lower(), name_t.lower()).ratio()
    return (f"Entity H: {row['text_h']}\nEntity T: {row['text_t']}\n"
            f"Distance(H,T): {dist:.1f} meters\nName similarity(H,T): {sim:.2f}\n"
            f"Answer (A/B/C/D):")


preds, trues = [], []
t0 = time.time()
for i, row in enumerate(rows, 1):
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': build_prompt(row)},
    ]
    if tok.chat_template is not None:
        inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(hp.device)
    else:
        # base (non-chat) model: standard Alpaca-style instruction format
        text = (f"### Instruction:\n{SYSTEM_PROMPT}\n\n"
                f"### Input:\n{build_prompt(row)}\n\n### Response:\n")
        inputs = tok(text, return_tensors='pt').to(hp.device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :]
    restricted = torch.stack([logits[letter_ids[l]] for l in letters])
    probs = torch.softmax(restricted.float(), dim=0)
    probs_d = {l: float(p) for l, p in zip(letters, probs)}
    pred_letter = max(probs_d, key=probs_d.get)
    pred = LETTER_TO_RELATION[pred_letter]
    preds.append(pred)
    trues.append(row['true_label'])
    if i % 200 == 0 or i == len(rows):
        print(f'[{i}/{len(rows)}] elapsed={time.time()-t0:.1f}s')

acc = sum(1 for p, t in zip(preds, trues) if p == t) / len(preds)
per_class_f1 = {}
for c in range(4):
    tp = sum(1 for p, t in zip(preds, trues) if p == c and t == c)
    fp = sum(1 for p, t in zip(preds, trues) if p == c and t != c)
    fn = sum(1 for p, t in zip(preds, trues) if p != c and t == c)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    per_class_f1[RELATIONS[c]] = round(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0, 4)
macro_f1 = sum(per_class_f1.values()) / 4
dist = {RELATIONS[c]: preds.count(c) for c in range(4)}

print(f'\n=== {hp.system} on {hp.city} escalated subset ({len(rows)} examples) ===')
print(f'Accuracy: {acc*100:.2f}%  Macro-F1: {macro_f1*100:.2f}%')
print('Per-class F1:', per_class_f1)
print('Prediction distribution:', dist)

out = {
    'city': hp.city, 'model_id': model_id, 'n_escalated': len(rows),
    'elapsed_seconds': time.time() - t0, 'accuracy': acc, 'macro_f1': macro_f1,
    'per_class_f1': per_class_f1, 'prediction_distribution': dist,
    'predictions': [{'true_label': t, 'pred': p} for t, p in zip(trues, preds)],
}
out_path = f'phase_b_agent_{hp.system}_{hp.city}.json'
with open(out_path, 'w') as f:
    json.dump(out, f)
print(f'Wrote {out_path}')

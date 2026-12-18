"""Runs the fine-tuned agent tier on EVERY test pair (not just the escalated
subset) -- needed for the 'escalate everything' baseline and the BARGAIN-
style calibration comparison. Same MCQ+logit scoring as eval_finetuned_agent.py,
reading from phase_b_full_rows_{city}.json's 'rows' instead of the escalated-
only subset.

Usage: python eval_agent_fullset.py --city sin --adapter_dir phase_b_lora_adapter_7b_v7_heldout_sin --device cuda:0
"""
import argparse
import json
import os
import time
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt, LETTER_TO_RELATION, RELATIONS


def macro_f1_and_acc(preds, trues, n_classes=4):
    per_class = {}
    for c in range(n_classes):
        tp = sum(1 for p, t in zip(preds, trues) if p == c and t == c)
        fp = sum(1 for p, t in zip(preds, trues) if p == c and t != c)
        fn = sum(1 for p, t in zip(preds, trues) if p != c and t == c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[RELATIONS[c]] = round(f1, 4)
    macro_f1 = sum(per_class.values()) / n_classes
    acc = sum(1 for p, t in zip(preds, trues) if p == t) / len(preds)
    return acc, macro_f1, per_class


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, required=True)
    parser.add_argument('--in_path', type=str, default=None)
    parser.add_argument('--out_path', type=str, default=None)
    parser.add_argument('--base_model_id', type=str, default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--adapter_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--limit', type=int, default=None)
    hp = parser.parse_args()

    BASE = os.path.dirname(os.path.abspath(__file__))
    in_path = hp.in_path or f'{BASE}/phase_b_full_rows_{hp.city}.json'
    out_path = hp.out_path or f'{BASE}/phase_b_agent_fullset_{hp.city}.json'

    with open(in_path) as f:
        data = json.load(f)
    rows = data['rows']
    if hp.limit:
        rows = rows[:hp.limit]

    print(f'Loading base {hp.base_model_id} + LoRA adapter {hp.adapter_dir} ...')
    tok = AutoTokenizer.from_pretrained(hp.base_model_id)
    base = AutoModelForCausalLM.from_pretrained(hp.base_model_id, dtype=torch.float16, device_map=hp.device)
    model = PeftModel.from_pretrained(base, hp.adapter_dir)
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

    results = []
    preds, trues = [], []
    t_start = time.time()

    for n_done, row in enumerate(rows, 1):
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': build_prompt(row)},
        ]
        inputs = tok.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True, return_tensors='pt'
        ).to(hp.device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
        restricted = torch.stack([logits[letter_ids[l]] for l in letters])
        probs = torch.softmax(restricted.float(), dim=0)
        probs_d = {l: float(p) for l, p in zip(letters, probs)}
        pred_letter = max(probs_d, key=probs_d.get)
        pred = LETTER_TO_RELATION[pred_letter]

        preds.append(pred)
        trues.append(row['true_label'])
        results.append({
            'idx': row['idx'], 'id_h': row['id_h'], 'id_t': row['id_t'],
            'true_label': row['true_label'], 'cheap_pred': row['cheap_pred'],
            'cheap_prob': row['cheap_prob'], 'accepted': row['accepted'],
            'agent_pred': pred, 'agent_confidence': probs_d[pred_letter],
        })

        if n_done % 500 == 0 or n_done == len(rows):
            acc, macro_f1, _ = macro_f1_and_acc(preds, trues)
            elapsed = time.time() - t_start
            print(f'[{n_done}/{len(rows)}] acc={acc:.3f} macro_f1={macro_f1:.3f} '
                  f'elapsed={elapsed:.1f}s ({elapsed/n_done:.3f}s/pair)')

    elapsed = time.time() - t_start
    acc, macro_f1, per_class = macro_f1_and_acc(preds, trues)

    out = {
        'city': data['city'], 'base_model_id': hp.base_model_id, 'adapter_dir': hp.adapter_dir,
        'n_total': len(results), 'elapsed_seconds': elapsed,
        'accuracy': acc, 'macro_f1': macro_f1, 'per_class_f1': per_class,
        'predictions': results,
    }
    with open(out_path, 'w') as f:
        json.dump(out, f)

    print(f'\n=== Fine-tuned agent on {hp.city} FULL test set ({len(results)} examples) ===')
    print(f'Accuracy:  {acc*100:.2f}%')
    print(f'Macro-F1:  {macro_f1*100:.2f}%')
    for name, f1 in per_class.items():
        print(f'    {name:16s} F1={f1:.3f}')
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()

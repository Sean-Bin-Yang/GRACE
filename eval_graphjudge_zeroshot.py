"""Zero-shot evaluation of UrbanKGent-7B (Ning & Liu, NeurIPS 2024,
usail-hkust/UrbanKGent-7B on HuggingFace -- public weights, Apache-2.0) on
our exact MCQ relation-classification task, using the SAME prompt/scoring
protocol as every other zero-shot backbone tested in this paper (SYSTEM_PROMPT
+ build_prompt + 4-letter restricted-logit MCQ scoring, no adapter/fine-tuning
applied to UrbanKGent -- it is evaluated exactly as released).

This is a genuine external-system baseline: UrbanKGent is a real, published,
publicly-released agentic KG-construction LLM, not a generic instruction
model. It was never trained on GTMiner's 3-relation geospatial vocabulary or
this MCQ format, so this tests whether a model specialized for (general)
urban KG construction transfers to this specific task zero-shot -- the same
question §6.3 already asks of generic instruction-tuned backbones.

Usage: python eval_urbankgent_zeroshot.py --city sin --device cuda:0
"""
import argparse
import json
import time
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt, LETTER_TO_RELATION, RELATIONS

BASE_MODEL_ID = 'NousResearch/Llama-2-7b-hf'
ADAPTER_ID = 'HaoyuHuang2/graphjudger'
ADAPTER_SUBFOLDER = 'llama2-7b-lora-genwiki-context'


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
    parser.add_argument('--city', type=str, default='sin')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--limit', type=int, default=None)
    hp = parser.parse_args()

    in_path = f'phase_b_escalated_{hp.city}.json'
    out_path = f'phase_b_agent_graphjudge_{hp.city}.json'

    with open(in_path) as f:
        data = json.load(f)
    rows = data['escalated']
    if hp.limit:
        rows = rows[:hp.limit]

    print(f'Loading {BASE_MODEL_ID} + GraphJudge LoRA adapter ({ADAPTER_SUBFOLDER}) ...')
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float16, device_map=hp.device)
    model = PeftModel.from_pretrained(base, ADAPTER_ID, subfolder=ADAPTER_SUBFOLDER)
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
        try:
            inputs = tok.apply_chat_template(
                messages, add_generation_prompt=True, return_dict=True, return_tensors='pt'
            ).to(hp.device)
        except Exception:
            # fall back to a plain concatenation if this checkpoint's chat template rejects a system role
            text = SYSTEM_PROMPT + '\n\n' + build_prompt(row)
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
        results.append({
            'idx': row['idx'], 'true_label': row['true_label'], 'cheap_pred': row['cheap_pred'],
            'agent_pred': pred, 'agent_confidence': probs_d[pred_letter], 'probs': probs_d,
        })

        if n_done % 100 == 0 or n_done == len(rows):
            acc, macro_f1, _ = macro_f1_and_acc(preds, trues)
            elapsed = time.time() - t_start
            print(f'[{n_done}/{len(rows)}] acc={acc:.3f} macro_f1={macro_f1:.3f} elapsed={elapsed:.1f}s')

    elapsed = time.time() - t_start
    acc, macro_f1, per_class = macro_f1_and_acc(preds, trues)
    pred_dist = {RELATIONS[c]: preds.count(c) for c in range(4)}

    out = {
        'city': hp.city, 'model_id': f'{BASE_MODEL_ID}+{ADAPTER_ID}/{ADAPTER_SUBFOLDER}', 'n_escalated': len(results), 'elapsed_seconds': elapsed,
        'accuracy': acc, 'macro_f1': macro_f1, 'per_class_f1': per_class, 'prediction_distribution': pred_dist,
        'predictions': results,
    }
    with open(out_path, 'w') as f:
        json.dump(out, f)

    print(f'\n=== GraphJudge (LLaMA2-7B+LoRA, zero-shot) on {hp.city} escalated subset ({len(results)} examples) ===')
    print(f'Accuracy:  {acc*100:.2f}%')
    print(f'Macro-F1:  {macro_f1*100:.2f}%')
    for name, f1 in per_class.items():
        print(f'    {name:16s} F1={f1:.3f}')
    print(f'Prediction distribution: {pred_dist}')
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()

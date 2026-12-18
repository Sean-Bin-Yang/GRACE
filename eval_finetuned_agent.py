"""Phase B fine-tuning step 3 (run under grace_agent env).

Evaluates the LoRA-finetuned agent (trained on tor/sea/mel's hard TRAIN
examples) on Singapore's held-out escalated TEST set — the cross-city
transfer test. Reuses the same MCQ+logit scoring as
run_agent_tier_calibrated.py for a direct, apples-to-apples comparison
against the untrained (zero-shot) baselines.

Usage: python eval_finetuned_agent.py --city sin --adapter_dir phase_b_lora_adapter_7b
"""
import argparse
import json
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from run_agent_tier_calibrated import (
    SYSTEM_PROMPT, build_prompt, LETTER_TO_RELATION, RELATIONS,
)

RELATIONS_IDX = list(range(4))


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
    parser.add_argument('--in_path', type=str, default=None)
    parser.add_argument('--out_path', type=str, default=None)
    parser.add_argument('--base_model_id', type=str, default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--adapter_dir', type=str, default='phase_b_lora_adapter_7b')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--limit', type=int, default=None)
    hp = parser.parse_args()

    in_path = hp.in_path or f'phase_b_escalated_{hp.city}.json'
    out_path = hp.out_path or f'phase_b_agent_finetuned_{hp.city}.json'

    with open(in_path) as f:
        data = json.load(f)
    rows = data['escalated']
    if hp.limit:
        rows = rows[:hp.limit]

    print(f'Loading base {hp.base_model_id} + LoRA adapter {hp.adapter_dir} ...')
    tok = AutoTokenizer.from_pretrained(hp.base_model_id)
    base = AutoModelForCausalLM.from_pretrained(hp.base_model_id, dtype=torch.float16, device_map=hp.device)
    model = PeftModel.from_pretrained(base, hp.adapter_dir)
    model.eval()
    input_device = next(model.parameters()).device if hp.device == 'auto' else hp.device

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
        ).to(input_device)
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
            'agent_pred': pred, 'agent_confidence': probs_d[pred_letter],
            'probs': probs_d,
        })

        if n_done % 100 == 0 or n_done == len(rows):
            acc, macro_f1, _ = macro_f1_and_acc(preds, trues)
            elapsed = time.time() - t_start
            print(f'[{n_done}/{len(rows)}] acc={acc:.3f} macro_f1={macro_f1:.3f} '
                  f'elapsed={elapsed:.1f}s ({elapsed/n_done:.3f}s/pair)')

    elapsed = time.time() - t_start
    acc, macro_f1, per_class = macro_f1_and_acc(preds, trues)

    out = {
        'city': data['city'], 'base_model_id': hp.base_model_id, 'adapter_dir': hp.adapter_dir,
        'n_escalated': len(results), 'elapsed_seconds': elapsed,
        'accuracy': acc, 'macro_f1': macro_f1, 'per_class_f1': per_class,
        'predictions': results,
    }
    with open(out_path, 'w') as f:
        json.dump(out, f)

    print(f'\n=== Fine-tuned agent on {hp.city} escalated subset ({len(results)} examples) ===')
    print(f'Accuracy:  {acc*100:.2f}%')
    print(f'Macro-F1:  {macro_f1*100:.2f}%')
    for name, f1 in per_class.items():
        print(f'    {name:16s} F1={f1:.3f}')
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()

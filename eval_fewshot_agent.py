"""Few-shot (in-context) vs. zero-shot vs. fine-tuned comparison for the
agent tier, on the BASE model (no LoRA) -- tests whether prompting alone
gets close to what fine-tuning buys, using the same MCQ+logit scoring as
run_agent_tier_calibrated.py / eval_finetuned_agent.py for a direct,
apples-to-apples comparison.

Usage: python eval_fewshot_agent.py --city mel --k 8 --device cuda:0 \
    --out_path fewshot_mel.json
"""
import argparse
import json
import random
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt, LETTER_TO_RELATION, RELATIONS

LETTER_OF = {v: k for k, v in LETTER_TO_RELATION.items()}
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
    acc = sum(1 for p, t in zip(preds, trues) if p == t) / len(preds) if preds else 0.0
    return acc, macro_f1, per_class


def pick_exemplars(rows, k, seed=0):
    by_class = {}
    for r in rows:
        by_class.setdefault(r['true_label'], []).append(r)
    rng = random.Random(seed)
    for c in by_class:
        rng.shuffle(by_class[c])
    classes = sorted(by_class.keys())
    exemplars = []
    ci = 0
    while len(exemplars) < k and any(by_class[c] for c in classes):
        c = classes[ci % len(classes)]
        if by_class[c]:
            exemplars.append(by_class[c].pop())
        ci += 1
    return exemplars


def build_fewshot_prompt(exemplars, target_row):
    parts = []
    for ex in exemplars:
        parts.append(build_prompt(ex) + f"\nAnswer: {LETTER_OF[ex['true_label']]}")
    parts.append(build_prompt(target_row) + "\nAnswer:")
    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, required=True)
    parser.add_argument('--in_path', type=str, default=None)
    parser.add_argument('--k', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--model_id', type=str, default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--out_path', type=str, required=True)
    hp = parser.parse_args()

    in_path = hp.in_path or f'phase_b_escalated_{hp.city}.json'
    with open(in_path) as f:
        data = json.load(f)
    rows = data['escalated']

    exemplars = pick_exemplars(rows, hp.k, seed=hp.seed)
    exemplar_idxs = {ex['idx'] for ex in exemplars}
    eval_rows = [r for r in rows if r['idx'] not in exemplar_idxs]

    print(f'[{hp.city}] {len(exemplars)} exemplars (classes: '
          f'{[RELATIONS[e["true_label"]] for e in exemplars]}), '
          f'{len(eval_rows)} eval rows (of {len(rows)} escalated total)')

    print(f'[{hp.city}] Loading {hp.model_id} (base, no adapter) on {hp.device} ...', flush=True)
    tok = AutoTokenizer.from_pretrained(hp.model_id)
    model = AutoModelForCausalLM.from_pretrained(hp.model_id, dtype=torch.float16, device_map=hp.device)
    model.eval()

    letters = list(LETTER_TO_RELATION.keys())
    letter_ids = {}
    for letter in letters:
        for cand in [letter, ' ' + letter]:
            enc = tok.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                letter_ids[letter] = enc[0]
                break

    results = []
    preds, trues = [], []
    t_start = time.time()
    for n_done, row in enumerate(eval_rows, 1):
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': build_fewshot_prompt(exemplars, row)},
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
        results.append({'idx': row['idx'], 'true_label': row['true_label'],
                         'agent_pred': pred, 'agent_confidence': probs_d[pred_letter]})

        if n_done % 100 == 0 or n_done == len(eval_rows):
            acc, macro_f1, _ = macro_f1_and_acc(preds, trues)
            elapsed = time.time() - t_start
            print(f'  [{hp.city}] {n_done}/{len(eval_rows)} acc={acc:.3f} macro_f1={macro_f1:.3f} '
                  f'elapsed={elapsed:.1f}s', flush=True)

    acc, macro_f1, per_class = macro_f1_and_acc(preds, trues)
    out = {
        'city': hp.city, 'model_id': hp.model_id, 'k': hp.k, 'seed': hp.seed,
        'exemplar_idxs': sorted(exemplar_idxs), 'n_eval': len(eval_rows),
        'accuracy': acc, 'macro_f1': macro_f1, 'per_class_f1': per_class,
        'predictions': results,
    }
    with open(hp.out_path, 'w') as f:
        json.dump(out, f)
    print(f'[{hp.city}] acc={acc*100:.2f}% macro_f1={macro_f1*100:.2f}% wrote {hp.out_path}', flush=True)


if __name__ == '__main__':
    main()

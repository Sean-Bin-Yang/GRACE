"""Baseline: a reflection-agent (Extractor + Critic) loop, in the spirit of
FinReflectKG (Arun et al., ICAIF 2025) and LLM-Reflex-GeoKG -- reimplemented
as a general mechanism (their code is not public), not their literal system.

Pass 1 (Extractor): the exact same zero-shot MCQ+logit scoring used
throughout this paper's §6.3 diagnosis.
Pass 2 (Critic/Reflect): the model is shown its own pass-1 answer and asked
to review it against the evidence and give a final answer, which may agree
or differ -- a single-model self-critique loop, the same simplification
most reflection-loop systems make when a separate stronger judge model
isn't available.

Zero-shot Qwen2.5-7B-Instruct (same backbone family as the other §6.3
training-free interventions, for a direct, apples-to-apples comparison
against self-consistency/tool-augmentation/scale/calibrate-before-use).

Usage: python eval_reflection_agent.py --city sin --device cuda:0
"""
import argparse
import json
import time
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt, LETTER_TO_RELATION, RELATIONS

MODEL_ID = 'Qwen/Qwen2.5-7B-Instruct'

CRITIC_SYSTEM_PROMPT = (
    "You are reviewing a colleague's answer to a geospatial relation classification "
    "question. You are given the same evidence they saw and their proposed answer. "
    "Check whether the answer is actually supported by the evidence. If it is correct, "
    "confirm it. If it is not, give the correct answer instead. The options are:\n"
    "A. inside - H is physically located within T's premises\n"
    "B. same_as - H and T are two database records referring to the same real-world place\n"
    "C. serves - H provides a service to T without being inside it\n"
    "D. no_relationship - none of the above apply\n"
    "Respond with exactly one letter: A, B, C, or D."
)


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


def score_mcq(model, tok, device, letter_ids, letters, messages):
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors='pt'
    ).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :]
    restricted = torch.stack([logits[letter_ids[l]] for l in letters])
    probs = torch.softmax(restricted.float(), dim=0)
    probs_d = {l: float(p) for l, p in zip(letters, probs)}
    pred_letter = max(probs_d, key=probs_d.get)
    return pred_letter, probs_d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, default='sin')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--limit', type=int, default=None)
    hp = parser.parse_args()

    in_path = f'phase_b_escalated_{hp.city}.json'
    out_path = f'phase_b_agent_reflection_{hp.city}.json'

    with open(in_path) as f:
        data = json.load(f)
    rows = data['escalated']
    if hp.limit:
        rows = rows[:hp.limit]

    print(f'Loading {MODEL_ID} (zero-shot, reflection-agent 2-pass) ...')
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map=hp.device)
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

    letter_name = {'A': 'inside', 'B': 'same_as', 'C': 'serves', 'D': 'no_relationship'}

    results = []
    preds_pass1, preds_final, trues = [], [], []
    n_changed = 0
    t_start = time.time()

    for n_done, row in enumerate(rows, 1):
        evidence = build_prompt(row)

        # Pass 1: Extractor (identical protocol to every other zero-shot backbone in §6.3)
        msgs1 = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': evidence},
        ]
        letter1, probs1 = score_mcq(model, tok, hp.device, letter_ids, letters, msgs1)
        pred1 = LETTER_TO_RELATION[letter1]

        # Pass 2: Critic/Reflect -- shown its own pass-1 answer, asked to confirm or revise
        critic_user = (
            f"{evidence}\n\n"
            f"Proposed answer: {letter1} ({letter_name[letter1]}), "
            f"confidence {probs1[letter1]*100:.0f}%.\n"
            f"Is this correct? Give your final answer."
        )
        msgs2 = [
            {'role': 'system', 'content': CRITIC_SYSTEM_PROMPT},
            {'role': 'user', 'content': critic_user},
        ]
        letter2, probs2 = score_mcq(model, tok, hp.device, letter_ids, letters, msgs2)
        pred2 = LETTER_TO_RELATION[letter2]

        if letter2 != letter1:
            n_changed += 1

        preds_pass1.append(pred1)
        preds_final.append(pred2)
        trues.append(row['true_label'])
        results.append({
            'idx': row['idx'], 'true_label': row['true_label'], 'cheap_pred': row['cheap_pred'],
            'pass1_pred': pred1, 'pass1_confidence': probs1[letter1],
            'agent_pred': pred2, 'agent_confidence': probs2[letter2],
            'changed_on_reflection': letter2 != letter1,
        })

        if n_done % 100 == 0 or n_done == len(rows):
            acc1, mf1_1, _ = macro_f1_and_acc(preds_pass1, trues)
            acc2, mf1_2, _ = macro_f1_and_acc(preds_final, trues)
            elapsed = time.time() - t_start
            print(f'[{n_done}/{len(rows)}] pass1: acc={acc1:.3f} macro_f1={mf1_1:.3f}  '
                  f'after-reflection: acc={acc2:.3f} macro_f1={mf1_2:.3f}  '
                  f'changed={n_changed}/{n_done} elapsed={elapsed:.1f}s')

    elapsed = time.time() - t_start
    acc1, mf1_1, per_class1 = macro_f1_and_acc(preds_pass1, trues)
    acc2, mf1_2, per_class2 = macro_f1_and_acc(preds_final, trues)
    pred_dist_1 = {RELATIONS[c]: preds_pass1.count(c) for c in range(4)}
    pred_dist_2 = {RELATIONS[c]: preds_final.count(c) for c in range(4)}

    out = {
        'city': hp.city, 'model_id': MODEL_ID, 'mechanism': 'reflection-agent (FinReflectKG-style, reimplemented)',
        'n_escalated': len(results), 'elapsed_seconds': elapsed, 'n_changed_on_reflection': n_changed,
        'pass1_accuracy': acc1, 'pass1_macro_f1': mf1_1, 'pass1_per_class_f1': per_class1, 'pass1_prediction_distribution': pred_dist_1,
        'final_accuracy': acc2, 'final_macro_f1': mf1_2, 'final_per_class_f1': per_class2, 'final_prediction_distribution': pred_dist_2,
        'predictions': results,
    }
    with open(out_path, 'w') as f:
        json.dump(out, f)

    print(f'\n=== Reflection-agent (Qwen2.5-7B zero-shot) on {hp.city} escalated subset ({len(results)} examples) ===')
    print(f'Pass 1 (Extractor only):        Accuracy={acc1*100:.2f}%  Macro-F1={mf1_1*100:.2f}%  dist={pred_dist_1}')
    print(f'After reflection (Extractor+Critic): Accuracy={acc2*100:.2f}%  Macro-F1={mf1_2*100:.2f}%  dist={pred_dist_2}')
    print(f'Changed answer on reflection: {n_changed}/{len(results)} ({100*n_changed/len(results):.1f}%)')
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()

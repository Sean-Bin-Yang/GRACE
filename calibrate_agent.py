"""Phase B fine-tuning step 2b (run under grace_agent env).

Usage: python calibrate_agent.py --adapter_dir phase_b_lora_adapter_7b_balanced_heldout_mel --target_risk 0.15
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt, LETTER_TO_RELATION
import calibration

parser = argparse.ArgumentParser()
parser.add_argument('--base_model_id', type=str, default='Qwen/Qwen2.5-7B-Instruct')
parser.add_argument('--adapter_dir', type=str, required=True)
parser.add_argument('--calibration_split', type=str, default=None)
parser.add_argument('--target_risk', type=float, default=0.15,
                     help='target error rate for the agent\'s safety floor -- looser than Phase C\'s '
                          '0.05 for the cheap tier, since the agent tier is already the fallback path')
parser.add_argument('--delta', type=float, default=0.1)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--out', type=str, default=None)
hp = parser.parse_args()

calibration_split = hp.calibration_split or (hp.adapter_dir + '_calibration_split.json')
out_path = hp.out or (hp.adapter_dir + '_safety_floor.json')

with open(calibration_split) as f:
    cal_data = json.load(f)
rows = cal_data['rows']
print(f'Loaded {len(rows)} calibration examples (never trained on) from {calibration_split}')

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

confidences, corrects, preds, trues = [], [], [], []
for i, row in enumerate(rows, 1):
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

    confidences.append(probs_d[pred_letter])
    corrects.append(1 if pred == row['true_label'] else 0)
    preds.append(pred)
    trues.append(row['true_label'])

    if i % 200 == 0 or i == len(rows):
        print(f'[{i}/{len(rows)}]')

tau, diag = calibration.calibrate_threshold(confidences, corrects, hp.target_risk, hp.delta)

# also report the calibration split's raw quality (macro-F1), for use by
# select_model.py -- this is the ONLY quality signal model selection should
# use (never the held-out test city), to avoid selection-induced data leakage
RELATIONS = ['no_relationship', 'same_as', 'inside', 'serves']
per_class_f1 = {}
for c in range(4):
    tp = sum(1 for p, t in zip(preds, trues) if p == c and t == c)
    fp = sum(1 for p, t in zip(preds, trues) if p == c and t != c)
    fn = sum(1 for p, t in zip(preds, trues) if p != c and t == c)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    per_class_f1[RELATIONS[c]] = round(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0, 4)
calibration_macro_f1 = sum(per_class_f1.values()) / 4

print('\n=== Agent safety-floor calibration ===')
for k, v in diag.items():
    print(f'{k}: {v}')
print(f'safety_floor (tau): {tau}')
print(f'calibration-split macro-F1 (selection signal, never test data): {calibration_macro_f1*100:.2f}%')

with open(out_path, 'w') as f:
    json.dump({
        'adapter_dir': hp.adapter_dir, 'base_model_id': hp.base_model_id, 'tau': tau,
        'calibration_macro_f1': calibration_macro_f1, 'calibration_per_class_f1': per_class_f1,
        **diag,
    }, f)
print(f'Wrote {out_path}')

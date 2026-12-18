"""Variant of calibrate_agent.py that ALSO dumps per-example predictions
(matching phase_c_valid_agent_<city>.json's schema: idx, id_h, id_t,
true_label, agent_pred, agent_confidence), not just the aggregate
safety_floor.json -- needed so relation_gate.calibrate_relation_thresholds
can be run on model families other than the main Qwen2.5-7B checkpoints,
for a cross-backbone generality check.

Run under grace_agent env.

Usage: python score_calibration_split_per_example.py \
    --base_model_id Qwen/Qwen2.5-3B-Instruct \
    --adapter_dir phase_b_lora_adapter_qwen3b_heldout_sin \
    --device cuda:0
"""
import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt, LETTER_TO_RELATION

parser = argparse.ArgumentParser()
parser.add_argument('--base_model_id', type=str, required=True)
parser.add_argument('--adapter_dir', type=str, required=True)
parser.add_argument('--calibration_split', type=str, default=None)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--out', type=str, default=None)
hp = parser.parse_args()

calibration_split = hp.calibration_split or (hp.adapter_dir + '_calibration_split.json')
out_path = hp.out or (hp.adapter_dir + '_valid_scored.json')

with open(calibration_split) as f:
    cal_data = json.load(f)
rows = cal_data['rows']
print(f'Loaded {len(rows)} calibration examples from {calibration_split}')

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

predictions = []
for i, row in enumerate(rows):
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

    predictions.append({
        'idx': i,
        'id_h': row['id_h'], 'id_t': row['id_t'],
        'source_city': row['city'],
        'true_label': row['true_label'],
        'agent_pred': pred,
        'agent_confidence': probs_d[pred_letter],
    })

    if (i + 1) % 200 == 0 or i + 1 == len(rows):
        print(f'[{i + 1}/{len(rows)}]')

accuracy = sum(1 for p in predictions if p['agent_pred'] == p['true_label']) / len(predictions)
print(f'accuracy: {accuracy * 100:.2f}%')

with open(out_path, 'w') as f:
    json.dump({
        'adapter_dir': hp.adapter_dir, 'base_model_id': hp.base_model_id,
        'accuracy': accuracy, 'predictions': predictions,
    }, f)
print(f'Wrote {out_path}: {len(predictions)} examples')

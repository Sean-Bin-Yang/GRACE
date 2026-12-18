"""Phase B step 2, v2 (run under grace_agent env — modern transformers/
torch, does NOT need the cheap-tier training stack).


Usage: python run_agent_tier.py --city sin --model_id Qwen/Qwen2.5-1.5B-Instruct --k_samples 5
"""
import argparse
import json
import re
import time
from difflib import SequenceMatcher
from math import radians, sin, cos, sqrt, atan2
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# index must match config.relationships:
# {'NO_RELATIONSHIP': 0, 'SAME_AS': 1, 'INSIDE': 2, 'SERVES': 3}
RELATIONS = ['no_relationship', 'same_as', 'inside', 'serves']

SYSTEM_PROMPT = (
    "You are a geospatial relation classifier for a knowledge-graph "
    "construction pipeline. You are given two point-of-interest database "
    "records plus two precomputed tool outputs: the exact distance between "
    "them and a name-similarity score. Classify the relationship from "
    "entity H (head) to entity T (tail) as exactly one of:\n"
    "- inside: H is physically located within T's premises (e.g. a shop inside a mall)\n"
    "- same_as: H and T are two database records referring to the same real-world place (a high name-similarity score is strong evidence for this)\n"
    "- serves: H provides a service to T (e.g. a parking lot, bus stop, or ATM attached to T) without being inside it\n"
    "- no_relationship: none of the above apply\n"
    "A short distance alone does not imply inside/serves — many nearby entities are unrelated.\n"
    "Answer with exactly one of these four words and nothing else."
)


# --- Tool 1: haversine distance, same formula as functions.compute_dist ---
def tool_haversine_distance(lat1, lon1, lat2, lon2):
    R = 6373.0
    lat1, lon1, lat2, lon2 = map(radians, (float(lat1), float(lon1), float(lat2), float(lon2)))
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return round(R * c * 1000)  # meters


# --- Tool 2: name similarity, same primitive functions.similar() uses ---
_NAME_RE = re.compile(r'COL name VAL (.*?) COL')


def _extract_name(text):
    m = _NAME_RE.search(text + ' COL')  # ensure a trailing 'COL' so the regex always matches
    return m.group(1).strip() if m else text.strip()


def tool_name_similarity(text_h, text_t):
    return SequenceMatcher(None, _extract_name(text_h).lower(), _extract_name(text_t).lower()).ratio()


def build_prompt(row):
    dist_m = None
    try:
        dist_m = tool_haversine_distance(row['lat_h'], row['lon_h'], row['lat_t'], row['lon_t'])
    except (ValueError, TypeError):
        pass
    name_sim = tool_name_similarity(row['text_h'], row['text_t'])

    dist_str = f'{dist_m} meters' if dist_m is not None else 'unknown (missing coordinates)'
    return (
        f"Entity H: {row['text_h'].strip() or '(no attributes)'}\n"
        f"Entity T: {row['text_t'].strip() or '(no attributes)'}\n"
        f"[tool: haversine_distance] {dist_str}\n"
        f"[tool: name_similarity] {name_sim*100:.1f}%"
    )


def parse_relation(text):
    t = text.strip().lower()
    for i, name in enumerate(RELATIONS):
        if name in t:
            return i
    return 0  # unparseable output defaults to no_relationship


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, default='sin')
    parser.add_argument('--in_path', type=str, default=None)
    parser.add_argument('--out_path', type=str, default=None)
    parser.add_argument('--model_id', type=str, default='Qwen/Qwen2.5-1.5B-Instruct')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--multi_gpu', action='store_true',
                         help='use device_map="auto" to split a large model across all visible GPUs')
    parser.add_argument('--max_new_tokens', type=int, default=16)
    parser.add_argument('--k_samples', type=int, default=5, help='self-consistency: samples per pair')
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--limit', type=int, default=None, help='debug: only run the first N escalated pairs')
    hp = parser.parse_args()

    in_path = hp.in_path or f'phase_b_escalated_{hp.city}.json'
    out_path = hp.out_path or f'phase_b_agent_{hp.city}.json'

    with open(in_path) as f:
        data = json.load(f)

    rows = data['escalated']
    if hp.limit:
        rows = rows[:hp.limit]

    print(f'Loading {hp.model_id} ...')
    device_map = 'auto' if hp.multi_gpu else hp.device
    gen_device = 'cuda:0' if hp.multi_gpu else hp.device
    tok = AutoTokenizer.from_pretrained(hp.model_id)
    model = AutoModelForCausalLM.from_pretrained(hp.model_id, dtype=torch.float16, device_map=device_map)
    model.eval()
    hp.device = gen_device  # where to .to() the input tensors (model itself may span multiple GPUs)

    results = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    correct = 0
    t_start = time.time()

    for n_done, row in enumerate(rows, 1):
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': build_prompt(row)},
        ]
        inputs = tok.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True, return_tensors='pt'
        ).to(hp.device)
        prompt_len = inputs['input_ids'].shape[1]

        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=hp.max_new_tokens,
                do_sample=True, temperature=hp.temperature, top_p=0.9,
                num_return_sequences=hp.k_samples,
            )

        votes = []
        completion_texts = []
        completion_tok_count = 0
        for seq in out:
            completion_ids = seq[prompt_len:]
            completion_tok_count += len(completion_ids)
            completion_text = tok.decode(completion_ids, skip_special_tokens=True)
            completion_texts.append(completion_text)
            votes.append(parse_relation(completion_text))

        vote_counts = Counter(votes)
        pred, top_count = vote_counts.most_common(1)[0]
        agreement = top_count / len(votes)

        total_prompt_tokens += prompt_len  # prompt is shared across the k samples (one forward pass, num_return_sequences)
        total_completion_tokens += completion_tok_count
        if pred == row['true_label']:
            correct += 1

        results.append({
            'idx': row['idx'], 'id_h': row['id_h'], 'id_t': row['id_t'],
            'true_label': row['true_label'], 'cheap_pred': row['cheap_pred'],
            'agent_pred': pred, 'agent_confidence': agreement,
            'agent_votes': votes, 'agent_raw_outputs': completion_texts,
            'prompt_tokens': prompt_len, 'completion_tokens': completion_tok_count,
        })

        if n_done % 50 == 0 or n_done == len(rows):
            elapsed = time.time() - t_start
            print(f'[{n_done}/{len(rows)}] running acc={correct/n_done:.3f} '
                  f'elapsed={elapsed:.1f}s ({elapsed/n_done:.3f}s/pair)')

    elapsed = time.time() - t_start

    out = {
        'city': data['city'], 'model_id': hp.model_id, 'k_samples': hp.k_samples,
        'n_escalated': len(results), 'elapsed_seconds': elapsed,
        'total_prompt_tokens': total_prompt_tokens,
        'total_completion_tokens': total_completion_tokens,
        'agent_accuracy': correct / len(results) if results else None,
        'predictions': results,
    }
    with open(out_path, 'w') as f:
        json.dump(out, f)

    print(f'\nDone: {len(results)} pairs x {hp.k_samples} samples in {elapsed:.1f}s '
          f'({elapsed/max(len(results),1):.3f}s/pair)')
    print(f'Agent-tier accuracy on escalated subset: {correct}/{len(results)} = {correct/max(len(results),1)*100:.2f}%')
    print(f'Tokens: {total_prompt_tokens} prompt + {total_completion_tokens} completion')
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()

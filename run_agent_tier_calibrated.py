"""Phase B step 2, v3 (run under grace_agent env).


Usage: python run_agent_tier_calibrated.py --city sin --model_id Qwen/Qwen2.5-7B-Instruct
"""
import argparse
import json
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# letter -> relation index, must match config.relationships:
# {'NO_RELATIONSHIP': 0, 'SAME_AS': 1, 'INSIDE': 2, 'SERVES': 3}
LETTER_TO_RELATION = {'A': 2, 'B': 1, 'C': 3, 'D': 0}  # A=inside, B=same_as, C=serves, D=no_relationship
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

PLACEHOLDER_ROWS = [
    {'text_h': 'COL name VAL N/A COL address VAL N/A COL categories VAL N/A',
     'text_t': 'COL name VAL N/A COL address VAL N/A COL categories VAL N/A',
     'lat_h': None, 'lon_h': None, 'lat_t': None, 'lon_t': None},
    {'text_h': 'COL name VAL [MASK] COL address VAL [MASK] COL categories VAL [MASK]',
     'text_t': 'COL name VAL [MASK] COL address VAL [MASK] COL categories VAL [MASK]',
     'lat_h': None, 'lon_h': None, 'lat_t': None, 'lon_t': None},
    {'text_h': '', 'text_t': '', 'lat_h': None, 'lon_h': None, 'lat_t': None, 'lon_t': None},
]
CALIBRATION_SMOOTHING = 0.05  # Laplace-style smoothing to avoid near-zero-division blowups


from run_agent_tier import tool_haversine_distance, tool_name_similarity  # reuse the same tools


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


def get_letter_token_ids(tok):
    """Find the token id each letter maps to when it's the very next token
    generated after 'Answer:' style context. We try a couple of common
    encodings (with/without leading space) and keep whichever the
    tokenizer treats as a single token, since chat-template whitespace
    conventions vary by model."""
    ids = {}
    for letter in LETTER_TO_RELATION:
        candidates = [letter, ' ' + letter]
        chosen = None
        for cand in candidates:
            enc = tok.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                chosen = enc[0]
                break
        if chosen is None:
            # fall back to the last token of the (possibly multi-token) encoding
            chosen = tok.encode(candidates[0], add_special_tokens=False)[-1]
        ids[letter] = chosen
    return ids


def score_relation_probs(model, tok, letter_ids, device, row):
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': build_prompt(row)},
    ]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors='pt'
    ).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :]  # next-token distribution

    letters = list(LETTER_TO_RELATION.keys())
    restricted_logits = torch.stack([logits[letter_ids[l]] for l in letters])
    probs = torch.softmax(restricted_logits.float(), dim=0)
    return {l: float(p) for l, p in zip(letters, probs)}, inputs['input_ids'].shape[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, default='sin')
    parser.add_argument('--in_path', type=str, default=None)
    parser.add_argument('--out_path', type=str, default=None)
    parser.add_argument('--model_id', type=str, default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--multi_gpu', action='store_true')
    parser.add_argument('--limit', type=int, default=None)
    hp = parser.parse_args()

    in_path = hp.in_path or f'phase_b_escalated_{hp.city}.json'
    out_path = hp.out_path or f'phase_b_agent_calibrated_{hp.city}.json'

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

    letter_ids = get_letter_token_ids(tok)
    print('letter -> token id:', letter_ids)

    # --- Step 1: content-free calibration (Zhao et al. 2021), averaged over
    # several placeholder variants, then Laplace-smoothed to avoid near-zero
    # denominators blowing up the calibration ratio below ---
    cf_samples = [score_relation_probs(model, tok, letter_ids, gen_device, r)[0] for r in PLACEHOLDER_ROWS]
    letters = list(LETTER_TO_RELATION.keys())
    cf_probs_raw = {l: sum(s[l] for s in cf_samples) / len(cf_samples) for l in letters}
    smoothed_total = 1 + CALIBRATION_SMOOTHING * len(letters)
    cf_probs = {l: (v + CALIBRATION_SMOOTHING) / smoothed_total for l, v in cf_probs_raw.items()}
    print('content-free (prior) probs, raw avg:', {k: round(v, 3) for k, v in cf_probs_raw.items()})
    print('content-free (prior) probs, smoothed:', {k: round(v, 3) for k, v in cf_probs.items()})

    results = []
    correct_raw = correct_cal = 0
    total_tokens = 0
    t_start = time.time()

    for n_done, row in enumerate(rows, 1):
        probs, prompt_len = score_relation_probs(model, tok, letter_ids, gen_device, row)
        total_tokens += prompt_len

        raw_letter = max(probs, key=probs.get)
        raw_pred = LETTER_TO_RELATION[raw_letter]

        calibrated = {l: probs[l] / max(cf_probs[l], 1e-6) for l in probs}
        z = sum(calibrated.values())
        calibrated = {l: v / z for l, v in calibrated.items()}
        cal_letter = max(calibrated, key=calibrated.get)
        cal_pred = LETTER_TO_RELATION[cal_letter]

        if raw_pred == row['true_label']:
            correct_raw += 1
        if cal_pred == row['true_label']:
            correct_cal += 1

        results.append({
            'idx': row['idx'], 'id_h': row['id_h'], 'id_t': row['id_t'],
            'true_label': row['true_label'], 'cheap_pred': row['cheap_pred'],
            'agent_pred_raw': raw_pred, 'agent_pred_calibrated': cal_pred,
            'agent_confidence': calibrated[cal_letter],
            'probs_raw': probs, 'probs_calibrated': calibrated,
            'prompt_tokens': prompt_len,
        })

        if n_done % 100 == 0 or n_done == len(rows):
            elapsed = time.time() - t_start
            print(f'[{n_done}/{len(rows)}] raw_acc={correct_raw/n_done:.3f} '
                  f'cal_acc={correct_cal/n_done:.3f} elapsed={elapsed:.1f}s ({elapsed/n_done:.3f}s/pair)')

    elapsed = time.time() - t_start
    # use the calibrated prediction as the agent's official output going forward
    out = {
        'city': data['city'], 'model_id': hp.model_id, 'method': 'mcq_calibrated',
        'content_free_probs': cf_probs,
        'n_escalated': len(results), 'elapsed_seconds': elapsed,
        'total_prompt_tokens': total_tokens, 'total_completion_tokens': len(results),  # 1 letter token per pair
        'agent_accuracy_raw': correct_raw / len(results) if results else None,
        'agent_accuracy_calibrated': correct_cal / len(results) if results else None,
        'predictions': [
            {**r, 'agent_pred': r['agent_pred_calibrated']} for r in results
        ],
    }
    with open(out_path, 'w') as f:
        json.dump(out, f)

    print(f'\nDone: {len(results)} pairs in {elapsed:.1f}s ({elapsed/max(len(results),1):.3f}s/pair)')
    print(f'Raw MCQ accuracy:        {correct_raw}/{len(results)} = {correct_raw/max(len(results),1)*100:.2f}%')
    print(f'Calibrated MCQ accuracy: {correct_cal}/{len(results)} = {correct_cal/max(len(results),1)*100:.2f}%')
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()

"""Records per-pair wall-clock latency for the fine-tuned agent tier (not
just the batch mean already reported in §6.6.3), to compute tail
percentiles (p50/p95/p99) for the paper's latency-SLA discussion.

Same model-loading and MCQ+logit-scoring path as eval_finetuned_agent.py,
with torch.cuda.synchronize() around each forward pass so the per-pair
timings reflect actual GPU completion, not just kernel-launch return.

Usage: python measure_agent_latency.py --city mel \
    --adapter_dir adapters/phase_b_lora_adapter_7b_ms_heldout_mel_seed0 \
    --device cuda:0
"""
import argparse
import json
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt, LETTER_TO_RELATION


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, required=True)
    parser.add_argument('--in_path', type=str, default=None)
    parser.add_argument('--base_model_id', type=str, default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--adapter_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--out_path', type=str, required=True)
    hp = parser.parse_args()

    in_path = hp.in_path or f'phase_b_escalated_{hp.city}.json'
    with open(in_path) as f:
        data = json.load(f)
    rows = data['escalated']

    print(f'[{hp.city}] Loading {hp.base_model_id} + {hp.adapter_dir} on {hp.device} ...', flush=True)
    tok = AutoTokenizer.from_pretrained(hp.base_model_id)
    base = AutoModelForCausalLM.from_pretrained(hp.base_model_id, dtype=torch.float16, device_map=hp.device)
    model = PeftModel.from_pretrained(base, hp.adapter_dir)
    model.eval()
    input_device = hp.device

    letters = list(LETTER_TO_RELATION.keys())
    letter_ids = {}
    for letter in letters:
        for cand in [letter, ' ' + letter]:
            enc = tok.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                letter_ids[letter] = enc[0]
                break

    # warm-up (exclude first-call CUDA context / kernel compilation overhead from the timed set)
    warm_row = rows[0]
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': build_prompt(warm_row)}]
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(input_device)
    with torch.no_grad():
        _ = model(**inputs).logits
    torch.cuda.synchronize()

    latencies_ms = []
    t_start = time.time()
    for n_done, row in enumerate(rows, 1):
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': build_prompt(row)},
        ]
        inputs = tok.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True, return_tensors='pt'
        ).to(input_device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
        restricted = torch.stack([logits[letter_ids[l]] for l in letters])
        probs = torch.softmax(restricted.float(), dim=0)
        _ = float(probs.max())  # force materialization before stopping the clock
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

        if n_done % 200 == 0 or n_done == len(rows):
            elapsed = time.time() - t_start
            print(f'  [{hp.city}] {n_done}/{len(rows)} elapsed={elapsed:.1f}s', flush=True)

    lat_sorted = sorted(latencies_ms)
    n = len(lat_sorted)
    def pct(p):
        idx = min(int(round(p / 100 * (n - 1))), n - 1)
        return lat_sorted[idx]

    summary = {
        'city': hp.city, 'adapter_dir': hp.adapter_dir, 'n': n,
        'mean_ms': sum(latencies_ms) / n,
        'p50_ms': pct(50), 'p90_ms': pct(90), 'p95_ms': pct(95), 'p99_ms': pct(99),
        'max_ms': lat_sorted[-1], 'min_ms': lat_sorted[0],
    }
    print(f'[{hp.city}] {summary}', flush=True)

    with open(hp.out_path, 'w') as f:
        json.dump({'summary': summary, 'latencies_ms': latencies_ms}, f)
    print(f'[{hp.city}] wrote {hp.out_path}', flush=True)


if __name__ == '__main__':
    main()

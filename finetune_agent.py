"""Phase B fine-tuning step 2 (run under grace_agent env).

LoRA-finetunes a Qwen2.5 backbone on the combined "hard" TRAIN examples
exported from tor/sea/mel by export_finetune_data.py — i.e. exactly the
distribution the agent tier will see once deployed in the cascade (cases
the cheap tier itself is unsure about), not a random sample. Held out:
Singapore, evaluated separately by eval_finetuned_agent.py. This mirrors
GeoKGM's own leave-one-city-out zero-shot transfer protocol, but for the
agent tier specifically.

Uses the same MCQ prompt format as run_agent_tier_calibrated.py so the
fine-tuned model can be evaluated the same way; the training signal is
teacher-forced on the single correct answer letter.

Usage: python finetune_agent.py --model_id Qwen/Qwen2.5-7B-Instruct --epochs 2
"""
import argparse
import json
import random
import time

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt

RELATION_TO_LETTER = {0: 'D', 1: 'B', 2: 'A', 3: 'C'}  # inverse of LETTER_TO_RELATION


class HardExampleDataset(Dataset):
    def __init__(self, rows, tok, max_len=512):
        self.rows = rows
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': build_prompt(row)},
        ]
        prompt_ids = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True, return_tensors='pt'
        )['input_ids'][0]
        letter = RELATION_TO_LETTER[row['true_label']]
        answer_ids = self.tok.encode(letter, add_special_tokens=False)
        eos_id = self.tok.eos_token_id

        input_ids = torch.cat([prompt_ids, torch.tensor(answer_ids), torch.tensor([eos_id])])
        labels = torch.cat([
            torch.full_like(prompt_ids, -100),
            torch.tensor(answer_ids),
            torch.tensor([eos_id]),
        ])
        if len(input_ids) > self.max_len:
            input_ids = input_ids[-self.max_len:]
            labels = labels[-self.max_len:]
        return input_ids, labels


def collate(batch, pad_id):
    max_len = max(len(x[0]) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        input_ids[i, :len(ids)] = ids
        labels[i, :len(lab)] = lab
        attn_mask[i, :len(ids)] = 1
    return input_ids, attn_mask, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_id', type=str, default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--train_cities', type=str, nargs='+', default=['tor', 'sea', 'mel'])
    parser.add_argument('--out_dir', type=str, default='phase_b_lora_adapter')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--grad_accum', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda:0',
                         help="single device string (e.g. 'cuda:0'), or 'auto' to shard the frozen base "
                              "model's layers across all visible GPUs via device_map='auto' -- needed for "
                              "backbones whose fp16 weights alone exceed one GPU's memory")
    parser.add_argument('--limit', type=int, default=None, help='debug: cap number of training examples')
    parser.add_argument('--max_per_city', type=int, default=None,
                         help='cap each source city\'s contribution to the training mix (random subsample) '
                              'so no single city dominates (e.g. Seattle '
                              'supplying 75%% of one held-out run\'s training data)')
    parser.add_argument('--uncapped_cities', type=str, nargs='*', default=[],
                         help='cities exempt from --max_per_city (e.g. the target city when its own '
                              'training-split hard examples are added; target-city fine-tuning experiment)')
    parser.add_argument('--data_pattern', type=str, default='phase_b_finetune_hard_{city}.json',
                         help="per-city training file ({city} is substituted); the target-city 'all' variant uses every "
                              "training-split pair of the target city")
    parser.add_argument('--calibration_frac', type=float, default=0.15,
                         help='fraction of the (post-cap) training mix to hold out as a calibration split '
                              '(never trained on -- the model reaches near-zero loss on true training data, '
                              'which makes its confidence there useless for calibration) for calibrate_agent.py')
    parser.add_argument('--calibration_out', type=str, default=None)
    hp = parser.parse_args()

    random.seed(hp.seed)
    torch.manual_seed(hp.seed)

    rows = []
    for city in hp.train_cities:
        with open(hp.data_pattern.format(city=city)) as f:
            d = json.load(f)
        city_rows = d['hard']
        if hp.max_per_city and city not in hp.uncapped_cities and len(city_rows) > hp.max_per_city:
            city_rows = random.sample(city_rows, hp.max_per_city)
        print(f'  {city}: {len(city_rows)}/{len(d["hard"])} examples used')
        rows.extend(city_rows)
    random.shuffle(rows)
    if hp.limit:
        rows = rows[:hp.limit]

    n_cal = int(len(rows) * hp.calibration_frac)
    calibration_rows, rows = rows[:n_cal], rows[n_cal:]
    calibration_out = hp.calibration_out or (hp.out_dir + '_calibration_split.json')
    with open(calibration_out, 'w') as f:
        json.dump({'train_cities': hp.train_cities, 'rows': calibration_rows}, f)
    print(f'Held out {len(calibration_rows)} examples as a calibration split (never trained on) -> {calibration_out}')
    print(f'Training on the remaining {len(rows)} examples from {hp.train_cities}')

    print(f'Loading {hp.model_id} ...')
    tok = AutoTokenizer.from_pretrained(hp.model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device_map = 'auto' if hp.device == 'auto' else hp.device
    model = AutoModelForCausalLM.from_pretrained(hp.model_id, dtype=torch.float16, device_map=device_map)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    input_device = next(model.parameters()).device if hp.device == 'auto' else hp.device

    lora_config = LoraConfig(
        r=hp.lora_r, lora_alpha=hp.lora_alpha, lora_dropout=0.05,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        task_type='CAUSAL_LM',
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = HardExampleDataset(rows, tok)
    loader = DataLoader(
        dataset, batch_size=hp.batch_size, shuffle=True,
        collate_fn=lambda b: collate(b, tok.pad_token_id),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=hp.lr)
    total_steps = (len(loader) // hp.grad_accum) * hp.epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.03 * total_steps), num_training_steps=total_steps)

    model.train()
    step = 0
    t_start = time.time()
    running_loss = 0.0
    opt.zero_grad()

    for epoch in range(hp.epochs):
        for i, (input_ids, attn_mask, labels) in enumerate(loader):
            input_ids, attn_mask, labels = input_ids.to(input_device), attn_mask.to(input_device), labels.to(input_device)
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = out.loss / hp.grad_accum
            loss.backward()
            running_loss += out.loss.item()

            if (i + 1) % hp.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    elapsed = time.time() - t_start
                    avg_loss = running_loss / (20 * hp.grad_accum)
                    print(f'epoch {epoch+1} step {step}/{total_steps} loss={avg_loss:.4f} '
                          f'elapsed={elapsed:.1f}s ({elapsed/step:.2f}s/opt-step)')
                    running_loss = 0.0

        print(f'--- epoch {epoch+1} done ---')

    model.save_pretrained(hp.out_dir)
    tok.save_pretrained(hp.out_dir)
    print(f'Saved LoRA adapter to {hp.out_dir}')


if __name__ == '__main__':
    main()

"""Phase B fine-tuning, domain-adversarial variant (run under grace_agent env).
Usage: python finetune_agent_dann.py --model_id Qwen/Qwen2.5-7B-Instruct --target_city mel
"""
import argparse
import json
import math
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt

RELATION_TO_LETTER = {0: 'D', 1: 'B', 2: 'A', 3: 'C'}


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


class GradientReversalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lambda_ = 0.0  # ramped up during training

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)


class DomainClassifier(nn.Module):
    def __init__(self, hidden_size, num_domains=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_domains),
        )

    def forward(self, x):
        return self.net(x)


class DANNExample:
    __slots__ = ('row', 'has_label', 'domain')

    def __init__(self, row, has_label, domain):
        self.row = row
        self.has_label = has_label
        self.domain = domain  # 0 = source, 1 = target


class DANNDataset(Dataset):
    def __init__(self, examples, tok, max_len=512):
        self.examples = examples
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': build_prompt(ex.row)},
        ]
        prompt_ids = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True, return_tensors='pt'
        )['input_ids'][0]
        eos_id = self.tok.eos_token_id

        if ex.has_label:
            letter = RELATION_TO_LETTER[ex.row['true_label']]
            answer_ids = self.tok.encode(letter, add_special_tokens=False)
            input_ids = torch.cat([prompt_ids, torch.tensor(answer_ids), torch.tensor([eos_id])])
            labels = torch.cat([
                torch.full_like(prompt_ids, -100), torch.tensor(answer_ids), torch.tensor([eos_id]),
            ])
        else:
            # target-domain, unlabeled: task loss fully masked, only used for the domain-adversarial term
            input_ids = torch.cat([prompt_ids, torch.tensor([eos_id])])
            labels = torch.full_like(input_ids, -100)

        if len(input_ids) > self.max_len:
            input_ids = input_ids[-self.max_len:]
            labels = labels[-self.max_len:]
        return input_ids, labels, ex.domain


def collate(batch, pad_id):
    max_len = max(len(x[0]) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    domains = torch.zeros(len(batch), dtype=torch.long)
    for i, (ids, lab, dom) in enumerate(batch):
        input_ids[i, :len(ids)] = ids
        labels[i, :len(lab)] = lab
        attn_mask[i, :len(ids)] = 1
        domains[i] = dom
    return input_ids, attn_mask, labels, domains


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_id', type=str, default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--source_cities', type=str, nargs='+', default=['sin', 'tor', 'sea'])
    parser.add_argument('--target_city', type=str, default='mel')
    parser.add_argument('--out_dir', type=str, default='phase_b_lora_adapter_7b_dann_mel')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--grad_accum', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--domain_lr', type=float, default=5e-4)
    parser.add_argument('--gamma', type=float, default=0.5, help='domain-loss weight in the total loss')
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--max_per_city', type=int, default=900)
    parser.add_argument('--max_target_unlabeled', type=int, default=900,
                         help='cap target-domain unlabeled examples used for the adversarial term')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--limit', type=int, default=None)
    hp = parser.parse_args()

    random.seed(hp.seed)
    torch.manual_seed(hp.seed)

    source_rows = []
    for city in hp.source_cities:
        with open(f'phase_b_finetune_hard_{city}.json') as f:
            d = json.load(f)
        rows = d['hard']
        if hp.max_per_city and len(rows) > hp.max_per_city:
            rows = random.sample(rows, hp.max_per_city)
        print(f'  source {city}: {len(rows)} labeled examples')
        source_rows.extend(rows)

    with open(f'phase_b_escalated_{hp.target_city}.json') as f:
        target_data = json.load(f)
    target_rows = [r for r in target_data['escalated']]
    if hp.max_target_unlabeled and len(target_rows) > hp.max_target_unlabeled:
        target_rows = random.sample(target_rows, hp.max_target_unlabeled)
    print(f'  target {hp.target_city}: {len(target_rows)} UNLABELED examples (domain-adversarial term only)')

    examples = [DANNExample(r, True, 0) for r in source_rows] + \
               [DANNExample(r, False, 1) for r in target_rows]
    random.shuffle(examples)
    if hp.limit:
        examples = examples[:hp.limit]
    print(f'Total training examples: {len(examples)} ({len(source_rows)} labeled source + {len(target_rows)} unlabeled target)')

    print(f'Loading {hp.model_id} ...')
    tok = AutoTokenizer.from_pretrained(hp.model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(hp.model_id, dtype=torch.float16, device_map=hp.device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=hp.lora_r, lora_alpha=hp.lora_alpha, lora_dropout=0.05,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        task_type='CAUSAL_LM',
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    hidden_size = model.config.hidden_size
    grl = GradientReversalLayer()
    domain_clf = DomainClassifier(hidden_size, num_domains=2).to(hp.device)  # kept in fp32 for stability; small module, negligible cost
    n_dc_params = sum(p.numel() for p in domain_clf.parameters())
    print(f'Domain classifier params: {n_dc_params:,}')

    dataset = DANNDataset(examples, tok)
    loader = DataLoader(
        dataset, batch_size=hp.batch_size, shuffle=True,
        collate_fn=lambda b: collate(b, tok.pad_token_id),
    )

    opt = torch.optim.AdamW([
        {'params': model.parameters(), 'lr': hp.lr},
        {'params': domain_clf.parameters(), 'lr': hp.domain_lr},
    ])
    total_opt_steps = (len(loader) // hp.grad_accum) * hp.epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.03 * total_opt_steps), num_training_steps=total_opt_steps)

    model.train()
    domain_clf.train()
    step = 0
    t_start = time.time()
    running_task_loss = running_domain_loss = 0.0
    opt.zero_grad()

    for epoch in range(hp.epochs):
        for i, (input_ids, attn_mask, labels, domains) in enumerate(loader):
            input_ids, attn_mask, labels, domains = (
                input_ids.to(hp.device), attn_mask.to(hp.device), labels.to(hp.device), domains.to(hp.device)
            )

            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels, output_hidden_states=True)
            task_loss = out.loss if torch.isfinite(out.loss) else torch.tensor(0.0, device=hp.device)

            last_hidden = out.hidden_states[-1]  # (batch, seq, hidden)
            last_real_pos = attn_mask.sum(dim=1) - 1
            pooled = last_hidden[torch.arange(last_hidden.size(0)), last_real_pos, :]

            progress = step / max(total_opt_steps, 1)
            grl.lambda_ = 2.0 / (1.0 + math.exp(-10 * progress)) - 1.0  # DANN schedule: 0 -> 1

            domain_logits = domain_clf(grl(pooled).float())
            domain_loss = nn.functional.cross_entropy(domain_logits, domains)

            loss = (task_loss + hp.gamma * domain_loss) / hp.grad_accum
            loss.backward()
            running_task_loss += task_loss.item()
            running_domain_loss += domain_loss.item()

            if (i + 1) % hp.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(domain_clf.parameters()), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    elapsed = time.time() - t_start
                    domain_acc = (domain_logits.argmax(-1) == domains).float().mean().item()
                    print(f'epoch {epoch+1} step {step}/{total_opt_steps} '
                          f'task_loss={running_task_loss/(20*hp.grad_accum):.4f} '
                          f'domain_loss={running_domain_loss/(20*hp.grad_accum):.4f} '
                          f'domain_acc(this batch)={domain_acc:.2f} grl_lambda={grl.lambda_:.3f} '
                          f'elapsed={elapsed:.1f}s')
                    running_task_loss = running_domain_loss = 0.0

        print(f'--- epoch {epoch+1} done ---')

    model.save_pretrained(hp.out_dir)
    tok.save_pretrained(hp.out_dir)
    torch.save(domain_clf.state_dict(), f'{hp.out_dir}_domain_classifier.pt')
    print(f'Saved LoRA adapter to {hp.out_dir} (domain classifier weights saved separately, not needed at inference)')


if __name__ == '__main__':
    main()

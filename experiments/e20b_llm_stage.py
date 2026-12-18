"""LLM tier on the escalated pairs of stage A, optimized
implementation of E19b (merged LoRA, shared system-prompt KV cache, right-padded suffix
batches of 32, length-sorted), one GPU. Timed from reading escalated.jsonl to writing the
predictions (prompt construction + tokenization + inference); model loading timed separately.
Usage: python e20b_llm_stage.py <city> <K> <seed>"""
import os, sys, json, time
ROOT = os.environ.get('GRACE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
E20_DIR = os.environ.get('E20_DIR', os.path.join(ROOT, 'e20_runs'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from run_agent_tier_calibrated import SYSTEM_PROMPT, build_prompt, LETTER_TO_RELATION

c, K, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = f'{E20_DIR}/{c}_k{K}' + os.environ.get('E20_TAG', '') + ('_all' if os.environ.get('E20_ESCALATE_ALL') == '1' else ''); BS = 32; DEV = 'cuda:0'
BASE = 'Qwen/Qwen2.5-7B-Instruct'

t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map=DEV)
model = PeftModel.from_pretrained(base, f'adapters/phase_b_lora_adapter_7b_ms_heldout_{c}_seed{seed}').merge_and_unload().eval()
letters = list(LETTER_TO_RELATION.keys()); lid = []
for l in letters:
    for cand in [l, ' ' + l]:
        enc = tok.encode(cand, add_special_tokens=False)
        if len(enc) == 1: lid.append(enc[0]); break
lid = torch.tensor(lid, device=DEV)
probe = tok.apply_chat_template([{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': '\x00'}],
                                add_generation_prompt=True, tokenize=False)
pre_text, post_text = probe.split('\x00')
pre_ids = tok(pre_text, return_tensors='pt', add_special_tokens=False).input_ids.to(DEV); P = pre_ids.shape[1]
with torch.no_grad():
    cache = model.model(pre_ids.repeat(BS, 1), use_cache=True).past_key_values
torch.cuda.synchronize(); t_load = time.perf_counter() - t0

t0 = time.perf_counter()
rows = [json.loads(l) for l in open(f'{D}/escalated.jsonl')]
suf = tok([build_prompt(r) + post_text for r in rows], add_special_tokens=False).input_ids
t_prep = time.perf_counter() - t0
order = np.argsort([-len(s) for s in suf], kind='stable')
pred = np.zeros(len(rows), int); conf = np.zeros(len(rows))
torch.cuda.synchronize(); t0 = time.perf_counter()
with torch.no_grad():
    for s in range(0, len(rows), BS):
        idx = order[s:s + BS]; m = len(idx)
        seqs = [suf[i] for i in idx] + [suf[idx[-1]]] * (BS - m)
        L = max(map(len, seqs))
        ids = torch.full((BS, L), tok.pad_token_id); att = torch.zeros((BS, P + L), dtype=torch.long); att[:, :P] = 1
        for j, sq in enumerate(seqs):
            ids[j, :len(sq)] = torch.tensor(sq); att[j, P:P + len(sq)] = 1
        ids, att = ids.to(DEV), att.to(DEV)
        pos = torch.arange(P, P + L, device=DEV).unsqueeze(0).expand(BS, -1)
        hs = model.model(input_ids=ids, attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True).last_hidden_state
        last = torch.tensor([len(sq) - 1 for sq in seqs], device=DEV)
        pr = torch.softmax(model.lm_head(hs[torch.arange(BS, device=DEV), last])[:, lid].float(), 1)[:m]
        cmax, amax = pr.max(1)
        pred[idx] = amax.cpu().numpy(); conf[idx] = cmax.cpu().numpy()
        cache.crop(P)
torch.cuda.synchronize(); t_inf = time.perf_counter() - t0
rel = np.array([LETTER_TO_RELATION[letters[p]] for p in pred])
np.savez(f'{D}/llm_s{seed}.npz', idx=np.array([r['idx'] for r in rows]), pred=rel, conf=conf)
st = {'city': c, 'K': K, 'seed': seed, 'n_escalated': len(rows), 'model_load_s': t_load, 'prompt_prep_s': t_prep,
      'llm_infer_s': t_inf, 'llm_s': t_prep + t_inf, 's_per_pair': (t_prep + t_inf) / max(1, len(rows))}
json.dump(st, open(f'{D}/stage_b_s{seed}.json', 'w'), indent=1)
print(st, flush=True)

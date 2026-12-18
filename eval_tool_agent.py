""" A tool-using ReAct / function-calling LLM agent baseline.

The agent replaces GRACE's LLM tier on the escalated test pairs (fixed-grid LTT, i.e. the pairs the
cheap tier does NOT accept). Unlike the deployed tier, it is NOT given the precomputed distance /
name-similarity: it starts from the two records' serialized attributes (same text serialization the
LLM tier sees, plus entity ids, without coordinates) and has to call real tools implemented over the
city's POI records (data/KGC/<city>/{train,valid,test}.csv; attributes only, never relation labels):

  get_entity(id)                      -> name, address, categories, lat, lon
  geo_distance(id_a, id_b)            -> haversine metres (same formula as the deployed tier)
  name_similarity(id_a, id_b)         -> SequenceMatcher ratio of lower-cased names (cheap-tier primitive)
  nearby(id, radius_m, k)             -> k nearest entities within radius (KD-tree), name/category/dist
  category_info(id)                   -> categories, their city-wide frequency, local category context

Loop: Qwen chat-template tool support (tools=[...] in apply_chat_template, <tool_call> JSON blocks),
greedy decoding, at most --max_steps tool rounds; the final round is run without tools and with an
explicit "answer now" instruction. Answer format "Answer: <A|B|C|D>" (same letter map as the deployed
tier, LETTER_TO_RELATION). Unparseable after the budget -> no_relationship, counted as parse failure.
Confidence = softmax over the 4 letter logits at the emitted answer token (used only as edge weight
in the consistency solver by e33_summary.py).

Pairs are processed in lock-step batches (--batch_size, left-padded greedy generation) for throughput.
Per-pair latency is therefore amortized (batch step wall time / #active pairs in that step + tool time);
run with --batch_size 1 to measure unamortized sequential latency (the queue does this on a sample).

Output: outputs/e33_tool_agent/<model>_<city>[_limitN][_tag].json with 'predictions'
(idx, id_h, id_t, true_label, cheap_pred, agent_pred, agent_confidence, n_calls, n_tool_calls,
prompt_tokens, completion_tokens, latency_s, parse_fail, tools_used, final_text) and 'summary'.
Progress is checkpointed to <out>.partial.jsonl after every batch; reruns resume from it and skip
entirely when the final output is complete.

Usage (env grace_agent):
  HF_HOME=hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python eval_tool_agent.py --city sin --device cuda:0 [--model_id Qwen/Qwen2.5-14B-Instruct --device auto]
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import time
from difflib import SequenceMatcher

import numpy as np

ROOT = os.environ.get('GRACE_ROOT', os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from run_agent_tier_calibrated import LETTER_TO_RELATION, RELATIONS  # noqa: E402
from run_agent_tier import tool_haversine_distance  # noqa: E402

OUT_DIR = 'outputs/e33_tool_agent'
LETTERS = ['A', 'B', 'C', 'D']
REL_TO_LETTER = {v: k for k, v in LETTER_TO_RELATION.items()}

SYSTEM_PROMPT = (
    "You are a geospatial relation classifier for a knowledge-graph construction pipeline. "
    "You are given two point-of-interest database records, entity H (head) and entity T (tail), "
    "each with its database id. You can call tools to look up coordinates, distances, name "
    "similarity, nearby places and category statistics. Investigate as needed (you may call up to "
    "{max_steps} rounds of tools), then choose the relationship from H to T:\n"
    "A. inside - H is physically located within T's premises (e.g. a shop inside a mall)\n"
    "B. same_as - H and T are two database records referring to the same real-world place\n"
    "C. serves - H provides a service to T (e.g. a parking lot, bus stop, or ATM attached to T) without being inside it\n"
    "D. no_relationship - none of the above apply\n"
    "A short distance alone does not imply inside/serves; many nearby entities are unrelated.\n"
    "When you are done, reply with a brief justification followed by a final line of the form "
    "'Answer: X' where X is exactly one of A, B, C, D."
)
FINAL_NUDGE = ("Tool budget exhausted. Based on the evidence so far, give your final answer now as a single "
               "line 'Answer: X' with X one of A, B, C, D.")
REPAIR_NUDGE = "Please give your final answer as a single line 'Answer: X' with X one of A, B, C, D."

TOOLS = [
    {'type': 'function', 'function': {
        'name': 'get_entity', 'description': 'Look up a POI record by id: name, address, categories, latitude, longitude.',
        'parameters': {'type': 'object', 'properties': {'id': {'type': 'string', 'description': 'entity id'}},
                       'required': ['id']}}},
    {'type': 'function', 'function': {
        'name': 'geo_distance', 'description': 'Great-circle (haversine) distance in metres between two POIs.',
        'parameters': {'type': 'object', 'properties': {'id_a': {'type': 'string'}, 'id_b': {'type': 'string'}},
                       'required': ['id_a', 'id_b']}}},
    {'type': 'function', 'function': {
        'name': 'name_similarity', 'description': 'String similarity (0-1) between the names of two POIs.',
        'parameters': {'type': 'object', 'properties': {'id_a': {'type': 'string'}, 'id_b': {'type': 'string'}},
                       'required': ['id_a', 'id_b']}}},
    {'type': 'function', 'function': {
        'name': 'nearby', 'description': 'The k nearest other POIs within radius_m metres of a POI, with name, categories and distance.',
        'parameters': {'type': 'object', 'properties': {
            'id': {'type': 'string'}, 'radius_m': {'type': 'number', 'description': 'search radius in metres (max 1000)'},
            'k': {'type': 'integer', 'description': 'max number of results (max 10)'}}, 'required': ['id']}}},
    {'type': 'function', 'function': {
        'name': 'category_info', 'description': ('Categories of a POI, how common each category is in the city, '
                                                 'and the most common categories among POIs within 50 m.'),
        'parameters': {'type': 'object', 'properties': {'id': {'type': 'string'}}, 'required': ['id']}}},
]


# ----------------------------------------------------------------------------- entity table + tools
def _clean(v):
    v = (v or '').strip()
    return '' if v.lower() in ('', 'nan', 'none') else v


def _cats(s):
    return [c.strip().lower() for c in re.split(r'[;,]', s) if c.strip()]


class EntityTools:
    """Real tools over the city's POI records (attributes only; relation labels are never read)."""

    def __init__(self, city, data_dir=os.path.join(ROOT, 'data', 'KGC')):
        from scipy.spatial import cKDTree
        self.ent = {}
        for split in ('train', 'valid', 'test'):
            with open(os.path.join(data_dir, city, f'{split}.csv'), newline='') as f:
                for r in csv.DictReader(f):
                    for s in ('h', 't'):
                        eid = _clean(r[f'{s}_id'])
                        if not eid:
                            continue
                        e = self.ent.setdefault(eid, {'id': eid, 'name': '', 'address': '', 'categories': '',
                                                      'lat': None, 'lon': None})
                        for k in ('name', 'address', 'categories'):
                            if not e[k]:
                                e[k] = _clean(r[f'{s}_{k}'])
                        if e['lat'] is None:
                            try:
                                la, lo = float(r[f'{s}_latitude']), float(r[f'{s}_longitude'])
                                if math.isfinite(la) and math.isfinite(lo):
                                    e['lat'], e['lon'] = la, lo
                            except (TypeError, ValueError):
                                pass
        self.geo_ids = [k for k, e in self.ent.items() if e['lat'] is not None]
        R = 6371000.0
        lat = np.radians([self.ent[k]['lat'] for k in self.geo_ids])
        lon = np.radians([self.ent[k]['lon'] for k in self.geo_ids])
        self.xyz = np.stack([R * np.cos(lat) * np.cos(lon), R * np.cos(lat) * np.sin(lon), R * np.sin(lat)], 1)
        self.tree = cKDTree(self.xyz)
        self.row_of = {k: i for i, k in enumerate(self.geo_ids)}
        self.cat_freq = {}
        for e in self.ent.values():
            for c in _cats(e['categories']):
                self.cat_freq[c] = self.cat_freq.get(c, 0) + 1

    # -- helpers
    def _get(self, eid):
        eid = str(eid).strip()
        if eid not in self.ent:
            raise KeyError(f'unknown entity id {eid!r}')
        return self.ent[eid]

    def _dist(self, a, b):
        if a['lat'] is None or b['lat'] is None:
            return None
        return tool_haversine_distance(a['lat'], a['lon'], b['lat'], b['lon'])

    def _neighbours(self, eid, radius_m, k):
        e = self._get(eid)
        if e['lat'] is None:
            return []
        idx = self.tree.query_ball_point(self.xyz[self.row_of[e['id']]], r=float(radius_m) * 1.001)
        out = []
        for j in idx:
            o = self.ent[self.geo_ids[j]]
            if o['id'] != e['id']:
                out.append((self._dist(e, o), o))
        out.sort(key=lambda x: (x[0], x[1]['id']))
        return out[:k] if k else out

    # -- tools
    def get_entity(self, id):
        e = self._get(id)
        return {'id': e['id'], 'name': e['name'] or None, 'address': e['address'] or None,
                'categories': e['categories'] or None, 'lat': e['lat'], 'lon': e['lon']}

    def geo_distance(self, id_a, id_b):
        d = self._dist(self._get(id_a), self._get(id_b))
        return {'distance_m': d} if d is not None else {'distance_m': None, 'note': 'missing coordinates'}

    def name_similarity(self, id_a, id_b):
        a, b = self._get(id_a)['name'].lower(), self._get(id_b)['name'].lower()
        return {'name_similarity': round(SequenceMatcher(None, a, b).ratio(), 3)}

    def nearby(self, id, radius_m=100, k=5):
        radius_m = min(max(float(radius_m if radius_m is not None else 100), 1.0), 1000.0)
        k = int(min(max(int(k if k is not None else 5), 1), 10))
        res = self._neighbours(id, radius_m, k)
        return {'id': str(id), 'radius_m': radius_m,
                'results': [{'id': o['id'], 'name': o['name'] or None, 'categories': o['categories'] or None,
                             'distance_m': d} for d, o in res]}

    def category_info(self, id):
        e = self._get(id)
        cats = _cats(e['categories'])
        local = {}
        nb = self._neighbours(id, 50, 0)
        for _, o in nb:
            for c in _cats(o['categories']):
                local[c] = local.get(c, 0) + 1
        top = sorted(local.items(), key=lambda x: (-x[1], x[0]))[:5]
        return {'id': e['id'], 'categories': cats or None,
                'city_frequency': {c: self.cat_freq.get(c, 0) for c in cats},
                'n_pois_within_50m': len(nb), 'top_categories_within_50m': dict(top)}

    def call(self, name, args):
        fn = {'get_entity': self.get_entity, 'geo_distance': self.geo_distance,
              'name_similarity': self.name_similarity, 'nearby': self.nearby,
              'category_info': self.category_info}.get(name)
        if fn is None:
            return {'error': f'unknown tool {name!r}; available: get_entity, geo_distance, name_similarity, nearby, category_info'}
        if not isinstance(args, dict):
            return {'error': 'arguments must be a JSON object'}
        try:
            return fn(**args)
        except KeyError as ex:
            return {'error': str(ex).strip('"')}
        except TypeError as ex:
            return {'error': f'bad arguments: {ex}'}
        except Exception as ex:  # never let a tool crash the run
            return {'error': f'{type(ex).__name__}: {ex}'}


# ----------------------------------------------------------------------------- parsing
_TC_RE = re.compile(r'<tool_call>\s*(.*?)\s*(?:</tool_call>|$)', re.S)


def parse_tool_calls(text):
    """Return (content_before_calls, [ {'name','arguments'} or {'error'} ])."""
    if '<tool_call>' not in text:
        return text, []
    head = text.split('<tool_call>', 1)[0].strip()
    calls = []
    for blob in _TC_RE.findall(text):
        blob = blob.strip()
        if not blob:
            continue
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            m = re.search(r'\{.*\}', blob, re.S)
            try:
                obj = json.loads(m.group(0)) if m else None
            except json.JSONDecodeError:
                obj = None
        if not isinstance(obj, dict) or 'name' not in obj:
            calls.append({'error': 'malformed tool call (expected JSON with "name" and "arguments")', 'raw': blob[:200]})
            continue
        args = obj.get('arguments', obj.get('parameters', {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append({'name': str(obj['name']), 'arguments': args if isinstance(args, dict) else {}})
    return head, calls


_NAME2L = [(r'no[_ ]?relation(?:ship)?', 'D'), (r'same[_ ]?as', 'B'), (r'inside', 'A'), (r'serves', 'C')]


def parse_answer(text):
    """Robustly extract the answer letter; None if impossible."""
    t = text.replace('**', '').replace('`', '')
    m = re.findall(r'(?i:final\s+answer|answer)\s*(?:is)?\s*[:：\-]?\s*\(?\s*([ABCD])\s*\)?(?![A-Za-z])', t)
    if m:
        return m[-1]
    m = re.findall(r'(?i:answer)\s*(?:is)?\s*[:：\-]?\s*\(?(' + '|'.join(p for p, _ in _NAME2L) + r')', t, re.I)
    if m:
        for p, l in _NAME2L:
            if re.fullmatch(p, m[-1], re.I):
                return l
    s = t.strip().strip('.').strip()
    if re.fullmatch(r'\(?([ABCD])\)?', s):
        return s.strip('()')
    m = re.findall(r'(?<![A-Za-z])([ABCD])[\.\)]\s*(?:inside|same|serves|no)', t, re.I)
    if m:
        return m[-1].upper()
    last = [ln.strip() for ln in t.strip().splitlines() if ln.strip()]
    if last:
        m = re.fullmatch(r'\(?([ABCD])\)?[\.\s]*(?:[-:].*)?', last[-1])
        if m:
            return m.group(1)
    return None


def serialize_record(eid, text):
    return f"id={eid} | {text.strip() or '(no attributes)'}"


def initial_messages(row, max_steps):
    user = (f"Entity H: {serialize_record(row['id_h'], row['text_h'])}\n"
            f"Entity T: {serialize_record(row['id_t'], row['text_t'])}\n"
            "What is the relationship from H to T?")
    return [{'role': 'system', 'content': SYSTEM_PROMPT.format(max_steps=max_steps)},
            {'role': 'user', 'content': user}]


# ----------------------------------------------------------------------------- metrics
def metrics(preds, trues):
    n = len(preds)
    conf = [[0] * 4 for _ in range(4)]  # conf[true][pred]
    for p, t in zip(preds, trues):
        conf[t][p] += 1
    per_class = {}
    for c in range(4):
        tp = conf[c][c]
        fp = sum(conf[t][c] for t in range(4)) - tp
        fn = sum(conf[c]) - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        per_class[RELATIONS[c]] = round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0
    present = [RELATIONS[c] for c in range(4) if sum(conf[c])]
    return {'n': n, 'accuracy': sum(conf[c][c] for c in range(4)) / n if n else None,
            'macro_f1_4class': sum(per_class.values()) / 4,
            'macro_f1_present_classes': (sum(per_class[c] for c in present) / len(present)) if present else None,
            'per_class_f1': per_class, 'confusion_true_by_pred': conf,
            'pred_distribution': {RELATIONS[c]: sum(conf[t][c] for t in range(4)) for c in range(4)}}


def summarize(preds_rows, extra):
    P = [r['agent_pred'] for r in preds_rows]
    T = [r['true_label'] for r in preds_rows]
    C = [r['cheap_pred'] for r in preds_rows]
    s = {'agent': metrics(P, T), 'cheap_on_same_pairs': metrics(C, T)}
    for k in ('n_calls', 'n_tool_calls', 'prompt_tokens', 'completion_tokens', 'latency_s'):
        v = [r[k] for r in preds_rows]
        s[f'mean_{k}'] = float(np.mean(v)) if v else None
        s[f'total_{k}'] = float(np.sum(v)) if v else None
    s['p50_latency_s'] = float(np.median([r['latency_s'] for r in preds_rows])) if preds_rows else None
    s['p95_latency_s'] = float(np.percentile([r['latency_s'] for r in preds_rows], 95)) if preds_rows else None
    s['parse_failures'] = int(sum(r['parse_fail'] for r in preds_rows))
    s['tool_errors'] = int(sum(r.get('tool_errors', 0) for r in preds_rows))
    tu = {}
    for r in preds_rows:
        for t in r['tools_used']:
            tu[t] = tu.get(t, 0) + 1
    s['tool_usage'] = tu
    s.update(extra)
    return s


# ----------------------------------------------------------------------------- agent loop
class LetterLogitRecorder:
    """LogitsProcessor that keeps only the letter-token logits at every decoding step."""

    def __init__(self, token_ids):
        self.token_ids = token_ids
        self.steps = []

    def __call__(self, input_ids, scores):
        self.steps.append(scores[:, self.token_ids].float().cpu())
        return scores


def run_batch(model, tok, tools, rows, hp, in_dev, letter_tok):
    import torch
    from transformers import LogitsProcessorList
    st = [{'row': r, 'msgs': initial_messages(r, hp.max_steps), 'done': False, 'n_calls': 0, 'n_tool_calls': 0,
           'tool_rounds': 0, 'ptok': 0, 'ctok': 0, 'lat': 0.0, 'letter': None, 'conf': None, 'tools_used': [],
           'tool_errors': 0, 'final_text': '', 'repairs': 0} for r in rows]
    all_ids = sorted({i for v in letter_tok.values() for i in v})
    col = {i: j for j, i in enumerate(all_ids)}
    max_calls = hp.max_steps + 2  # tool rounds + final no-tool round + one format-repair round
    for _ in range(max_calls):
        act = [s for s in st if not s['done']]
        if not act:
            break
        texts, use_tools = [], []
        for s in act:
            final = s['tool_rounds'] >= hp.max_steps or s['n_calls'] >= max_calls - 1
            if final and s['msgs'][-1]['role'] != 'user':
                s['msgs'].append({'role': 'user', 'content': FINAL_NUDGE})
            texts.append(tok.apply_chat_template(s['msgs'], tools=None if final else TOOLS,
                                                 add_generation_prompt=True, tokenize=False))
            use_tools.append(not final)
        enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(in_dev)
        rec = LetterLogitRecorder(all_ids)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=hp.max_new_tokens, do_sample=False, temperature=None,
                                 top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=tok.pad_token_id,
                                 logits_processor=LogitsProcessorList([rec]))
        dt = time.time() - t0
        gen = out[:, enc['input_ids'].shape[1]:].cpu()
        plen = enc['attention_mask'].sum(1).cpu().tolist()
        eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
                  else [model.generation_config.eos_token_id]) | {tok.pad_token_id}
        for b, s in enumerate(act):
            ids = gen[b].tolist()
            n_c = next((i for i, x in enumerate(ids) if x in eos), len(ids))
            ids = ids[:n_c]
            text = tok.decode(ids, skip_special_tokens=True)
            s['n_calls'] += 1
            s['ptok'] += int(plen[b])
            s['ctok'] += n_c + (1 if n_c < gen.shape[1] else 0)  # + the eos token
            s['lat'] += dt / len(act)
            head, calls = parse_tool_calls(text) if use_tools[b] else (text, [])
            if calls and s['tool_rounds'] < hp.max_steps:
                s['tool_rounds'] += 1
                calls = calls[:hp.max_calls_per_round]
                good = [c for c in calls if 'name' in c]
                s['msgs'].append({'role': 'assistant', 'content': head,
                                  'tool_calls': [{'type': 'function', 'function': {'name': c['name'], 'arguments': c['arguments']}}
                                                 for c in good]} if good else {'role': 'assistant', 'content': text})
                t1 = time.time()
                for c in calls:
                    res = tools.call(c['name'], c['arguments']) if 'name' in c else {'error': c['error']}
                    s['n_tool_calls'] += 1
                    s['tools_used'].append(c.get('name', '<malformed>'))
                    s['tool_errors'] += int('error' in res)
                    if 'name' in c:
                        s['msgs'].append({'role': 'tool', 'name': c['name'], 'content': json.dumps(res)})
                    else:
                        s['msgs'].append({'role': 'user', 'content': 'Tool call error: ' + json.dumps(res)})
                s['lat'] += time.time() - t1
                continue
            s['final_text'] = text
            letter = parse_answer(text)
            if letter is not None:
                s['letter'], s['done'] = letter, True
                # confidence: restricted softmax at the last generated letter token matching the answer
                for pos in range(n_c - 1, -1, -1):
                    if ids[pos] in letter_tok[letter]:
                        variant = letter_tok[letter].index(ids[pos])
                        lg = rec.steps[pos][b]
                        cand = torch.stack([lg[col[letter_tok[L][min(variant, len(letter_tok[L]) - 1)]]] for L in LETTERS])
                        s['conf'] = float(torch.softmax(cand, 0)[LETTERS.index(letter)])
                        break
            else:
                s['msgs'].append({'role': 'assistant', 'content': text})
                s['msgs'].append({'role': 'user', 'content': REPAIR_NUDGE})
                s['repairs'] += 1
                if s['repairs'] > 1 or s['n_calls'] >= max_calls:
                    s['done'] = True
    out = []
    for s in st:
        r = s['row']
        pf = s['letter'] is None
        pred = 0 if pf else LETTER_TO_RELATION[s['letter']]
        out.append({'idx': r['idx'], 'id_h': r['id_h'], 'id_t': r['id_t'], 'true_label': r['true_label'],
                    'cheap_pred': r['cheap_pred'], 'cheap_prob': r.get('cheap_prob'), 'agent_pred': pred,
                    'agent_letter': s['letter'], 'agent_confidence': s['conf'], 'parse_fail': int(pf),
                    'n_calls': s['n_calls'], 'n_tool_calls': s['n_tool_calls'], 'tool_rounds': s['tool_rounds'],
                    'prompt_tokens': s['ptok'], 'completion_tokens': s['ctok'], 'latency_s': round(s['lat'], 4),
                    'tools_used': s['tools_used'], 'tool_errors': s['tool_errors'],
                    'final_text': s['final_text'][-600:]})
    return out


def letter_token_ids(tok):
    ids = {}
    for L in LETTERS:
        v = []
        for cand in (L, ' ' + L):
            enc = tok.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                v.append(enc[0])
        ids[L] = v or [tok.encode(L, add_special_tokens=False)[-1]]
    return ids


def load_rows(city):
    os.environ.setdefault('GRACE_GRID', 'fixed')
    sys.path.insert(0, os.path.join(ROOT, 'experiments', 'revision_2026-10'))
    from revlib import exp
    e = exp(city)
    rows = json.load(open(os.path.join(ROOT, f'phase_b_full_rows_{city}.json')))['rows']
    assert len(rows) == e['n_total'], (len(rows), e['n_total'])
    esc = [i for i, a in enumerate(e['accepted']) if not a]
    for i in esc:
        assert rows[i]['idx'] == i and rows[i]['true_label'] == e['test_true'][i]
    return [rows[i] for i in esc], e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--city', default='sin')
    ap.add_argument('--model_id', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--device', default='cuda:0', help="cuda:N, cpu, or auto (multi-GPU, e.g. 14B)")
    ap.add_argument('--dtype', default='float16', choices=['float16', 'bfloat16', 'float32'])
    ap.add_argument('--max_steps', type=int, default=5, help='max tool-calling rounds')
    ap.add_argument('--max_calls_per_round', type=int, default=4)
    ap.add_argument('--max_new_tokens', type=int, default=256)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--tag', default='')
    ap.add_argument('--out_path', default=None)
    hp = ap.parse_args()

    rows, e = load_rows(hp.city)
    n_esc_total = len(rows)
    if hp.limit:
        rows = rows[:hp.limit]
    name = hp.model_id.split('/')[-1]
    out_path = hp.out_path or os.path.join(
        OUT_DIR, f"{name}_{hp.city}{f'_limit{hp.limit}' if hp.limit else ''}{f'_{hp.tag}' if hp.tag else ''}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        try:
            old = json.load(open(out_path))
            if old.get('complete') and len(old.get('predictions', [])) == len(rows):
                print(f'{out_path} already complete ({len(rows)} pairs); skipping')
                return
        except Exception:
            pass
        raise SystemExit(f'{out_path} exists but is incomplete; refusing to overwrite (move it or pass --out_path)')
    part = out_path + '.partial.jsonl'
    done = {}
    if os.path.exists(part):
        for ln in open(part):
            if ln.strip():
                r = json.loads(ln)
                done[r['idx']] = r
        print(f'resuming: {len(done)} pairs already in {part}')
    todo = [r for r in rows if r['idx'] not in done]
    print(f'{hp.city}: {n_esc_total} escalated test pairs (fixed-grid tau={e["tau"]}), running {len(rows)}, todo {len(todo)}',
          flush=True)

    t_load = time.time()
    tools = EntityTools(hp.city)
    print(f'entity table: {len(tools.ent)} entities ({len(tools.geo_ids)} with coordinates)', flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hp.model_id)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dmap = 'auto' if hp.device == 'auto' else hp.device
    model = AutoModelForCausalLM.from_pretrained(hp.model_id, dtype=getattr(torch, hp.dtype), device_map=dmap).eval()
    in_dev = model.get_input_embeddings().weight.device
    letter_tok = letter_token_ids(tok)
    print(f'loaded {hp.model_id} in {time.time()-t_load:.1f}s; letter ids {letter_tok}', flush=True)

    t0 = time.time()
    wall_gen = 0.0
    with open(part, 'a') as fp:
        for bi in range(0, len(todo), hp.batch_size):
            batch = todo[bi:bi + hp.batch_size]
            tb = time.time()
            res = run_batch(model, tok, tools, batch, hp, in_dev, letter_tok)
            wall_gen += time.time() - tb
            for r in res:
                done[r['idx']] = r
                fp.write(json.dumps(r) + '\n')
            fp.flush()
            k = bi + len(batch)
            cur = [done[r['idx']] for r in rows if r['idx'] in done]
            acc = np.mean([r['agent_pred'] == r['true_label'] for r in cur])
            print(f'[{len(cur)}/{len(rows)}] acc={acc:.3f} calls={np.mean([r["n_calls"] for r in cur]):.2f} '
                  f'tok={np.mean([r["prompt_tokens"]+r["completion_tokens"] for r in cur]):.0f} '
                  f'pf={sum(r["parse_fail"] for r in cur)} {(time.time()-t0)/k:.2f}s/pair', flush=True)

    preds = [done[r['idx']] for r in rows]
    summary = summarize(preds, {
        'wall_seconds_this_run': time.time() - t0, 'wall_seconds_generation_this_run': wall_gen,
        'pairs_this_run': len(todo), 'throughput_pairs_per_s_this_run': len(todo) / wall_gen if wall_gen else None})
    out = {'city': hp.city, 'model_id': hp.model_id, 'method': 'tool-using ReAct/function-calling agent (E33)',
           'tau_fixed_grid': e['tau'], 'n_escalated_total': n_esc_total, 'n_evaluated': len(preds),
           'complete': True, 'config': vars(hp), 'tools': [t['function']['name'] for t in TOOLS],
           'latency_note': ('latency_s is amortized over the lock-step batch (batch step time / active pairs + tool time); '
                            'use --batch_size 1 for sequential latency'),
           'summary': summary, 'predictions': preds}
    json.dump(out, open(out_path, 'w'))
    a, c = summary['agent'], summary['cheap_on_same_pairs']
    print(f"\n=== tool agent {name} on {hp.city} escalated ({len(preds)}) ===\n"
          f"agent acc {a['accuracy']*100:.2f}  macroF1 {a['macro_f1_4class']*100:.2f} | cheap acc {c['accuracy']*100:.2f}\n"
          f"calls {summary['mean_n_calls']:.2f}  tool calls {summary['mean_n_tool_calls']:.2f}  prompt tok {summary['mean_prompt_tokens']:.0f}  "
          f"compl tok {summary['mean_completion_tokens']:.0f}  latency {summary['mean_latency_s']:.2f}s  parse fails {summary['parse_failures']}\n"
          f"wrote {out_path}")


if __name__ == '__main__':
    main()

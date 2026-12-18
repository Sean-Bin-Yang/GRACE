"""Measured end-to-end run of GRACE on a replicated workload.
The city's raw test CSV is replicated K times with disjoint entity ids (as in E7/E19), then:
featurization (textualize + BERT tokenization + distance) with W worker processes,
cheap tier (fp16, batch 512, one GPU), LTT threshold on the real validation predictions
(fixed grid, as deployed), routing. Writes the escalated pairs (LLM prompt fields) and the
cheap-tier outputs to $E20_DIR/<city>_k<K>/ (default <repo>/e20_runs) for stage B (LLM) and C (consistency).
Usage: GRACE_GRID=fixed python e20a_cheap_stage.py <city> <K> <workers>"""
import os, sys, json, time, pickle
ROOT = os.environ.get('GRACE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
E20_DIR = os.environ.get('E20_DIR', os.path.join(ROOT, 'e20_runs'))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
import config
from functions import textualize, compute_dist, norm_d
from transformers import BertTokenizer

c, K, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ESC_ALL = os.environ.get('E20_ESCALATE_ALL') == '1'   # E25: escalate-everything baseline (tau = +inf)
OUT = f'{E20_DIR}/{c}_k{K}' + os.environ.get('E20_TAG', '') + ('_all' if ESC_ALL else ''); os.makedirs(OUT, exist_ok=True)
MAXLEN = 128
_tok = None


def _init():
    global _tok
    _tok = BertTokenizer.from_pretrained(config.model_names[config.default_model])
    torch.set_num_threads(1)


def featurize(args):
    """Same computation as model_functions.prepare_dataset, on a slice of rows."""
    rows, cols, rep = args
    X, D, Y, meta = [], [], [], []
    for r in range(rep[0], rep[1]):
        for this_row in rows:
            id1, lat1, lon1, e1, id2, lat2, lon2, e2 = textualize(this_row, cols)
            d = compute_dist(lat1, lon1, lat2, lon2)
            try:
                d = int(d)
            except ValueError:
                d = config.error_d
            x = _tok.tokenize('[CLS] ' + e1 + ' [SEP] ' + e2 + ' [SEP]')
            x = x + ['[PAD]'] * (MAXLEN - len(x)) if len(x) < MAXLEN else x[:MAXLEN]
            X.append(_tok.convert_tokens_to_ids(x)); D.append(norm_d(d)); Y.append(int(this_row[-1]))
            meta.append((f'{id1}#{r}', f'{id2}#{r}', e1, e2, lat1, lon1, lat2, lon2))
    return X, D, Y, meta


if __name__ == '__main__':
    T = {}
    path = config.path_prefix + config.kgc_path + c + '/test' + config.path_suffix
    path = os.environ.get('E20_CSV', path)   # optional: run on another candidate-pair CSV instead
    df = pd.read_csv(path, index_col=0); cols = df.columns
    rows = [df.iloc[i] for i in range(df.shape[0])]
    n0 = len(rows)
    # work items: (row slice, replica range); replicas are split so every worker gets equal work
    chunk = max(1, n0 // 4)
    items = []
    for r in range(K):
        for s in range(0, n0, chunk):
            items.append((rows[s:s + chunk], cols, (r, r + 1)))
    t0 = time.perf_counter()
    with Pool(W, initializer=_init) as pool:
        parts = pool.map(featurize, items, chunksize=1)
    T['featurize_s'] = time.perf_counter() - t0
    X = torch.tensor([x for p in parts for x in p[0]]); Dd = torch.tensor([d for p in parts for d in p[1]])
    Y = np.array([y for p in parts for y in p[2]]); meta = [m for p in parts for m in p[3]]
    del parts
    N = len(Y); print(c, K, 'pairs', N, 'featurize', round(T['featurize_s'], 1), flush=True)

    model = pickle.load(open(f'{ROOT}/saved_models/kgc_model_{c}.pkl', 'rb'))
    model.device = 'cuda'; model = model.to('cuda').eval()
    preds, probs = [], []
    with torch.no_grad(), torch.cuda.amp.autocast():
        model(X[:64].cuda(), Dd[:64].cuda(), (X[:64] != 0).long().cuda(), training=False)   # warm-up
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for i in range(0, N, 512):
            x = X[i:i + 512].cuda(non_blocking=True); d = Dd[i:i + 512].cuda(non_blocking=True)
            y = model(x, d, (x != 0).long(), training=False)
            probs.append(torch.exp(y.max(1).values).float()); preds.append(y.argmax(1))
        pred = torch.cat(preds).cpu().numpy(); prob = torch.cat(probs).cpu().numpy()
        torch.cuda.synchronize()
    T['cheap_s'] = time.perf_counter() - t0
    print(c, K, 'cheap', round(T['cheap_s'], 1), flush=True)

    from revlib import val, ltt_threshold, GRID100
    v = val(c)
    t0 = time.perf_counter(); tau = ltt_threshold(v['valid_probs'], v['valid_correct'], grid=GRID100); T['ltt_s'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    esc = np.arange(N) if ESC_ALL else np.nonzero(prob < tau)[0]
    with open(f'{OUT}/escalated.jsonl', 'w') as f:
        for i in esc:
            m = meta[i]
            f.write(json.dumps({'idx': int(i), 'id_h': m[0], 'id_t': m[1], 'text_h': m[2], 'text_t': m[3],
                                'lat_h': m[4], 'lon_h': m[5], 'lat_t': m[6], 'lon_t': m[7]}) + '\n')
    T['route_s'] = time.perf_counter() - t0
    np.savez(f'{OUT}/cheap.npz', pred=pred, prob=prob, y=Y, ids=np.array([(m[0], m[1]) for m in meta]))
    json.dump({'city': c, 'K': K, 'workers': W, 'pairs': N, 'tau': tau, 'n_escalated': int(len(esc)), **T},
              open(f'{OUT}/stage_a.json', 'w'), indent=1)
    print(c, K, {'tau': tau, 'n_escalated': len(esc), **T}, flush=True)

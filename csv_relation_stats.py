import csv
import json
from collections import defaultdict

REL_NAMES = {'0': 'NONE', '1': 'SAME_AS', '2': 'INSIDE', '3': 'SERVES', None: 'NO_PAIR'}
NONTRIVIAL = {'1', '2', '3'}


def load_city(city):
    pair_lookup = {}
    for split in ['train', 'valid', 'test']:
        with open(f'data/KGC/{city}/{split}.csv') as f:
            r = csv.DictReader(f)
            for row in r:
                h, t, rel = row['h_id'], row['t_id'], row['relationship']
                pair_lookup[(h, t)] = rel
    return pair_lookup


def build_graph(pair_lookup):
    out_edges = defaultdict(list)   # X -> [(Y, rel), ...]  for X-rel->Y
    in_edges = defaultdict(list)    # Y -> [(X, rel), ...]  for X-rel->Y
    for (h, t), rel in pair_lookup.items():
        if rel in NONTRIVIAL:
            out_edges[h].append((t, rel))
            in_edges[t].append((h, rel))
            if rel == '1':  # SAME_AS is symmetric
                out_edges[t].append((h, rel))
                in_edges[h].append((t, rel))
    return out_edges, in_edges


def lookup_relation(pair_lookup, x, z):
    if (x, z) in pair_lookup:
        return pair_lookup[(x, z)]
    if (z, x) in pair_lookup:
        return pair_lookup[(z, x)]
    return None


def mine_rules(pair_lookup, out_edges, in_edges, max_paths_per_y=5000):
    rule_stats = defaultdict(lambda: defaultdict(int))  # (r1, r2) -> {rel_or_None: count}
    n_paths = 0
    for y, incoming in in_edges.items():
        outgoing = out_edges.get(y, [])
        if not incoming or not outgoing:
            continue
        pairs_here = 0
        for x, r1 in incoming:
            for z, r2 in outgoing:
                if x == z:
                    continue
                pairs_here += 1
                if pairs_here > max_paths_per_y:
                    break
                rel = lookup_relation(pair_lookup, x, z)
                rule_stats[(r1, r2)][rel] += 1
                n_paths += 1
            if pairs_here > max_paths_per_y:
                break
    return rule_stats, n_paths


def summarize(rule_stats, min_support=20):
    rows = []
    for (r1, r2), dist in rule_stats.items():
        total = sum(dist.values())
        known = {k: v for k, v in dist.items() if k is not None}
        total_known = sum(known.values())
        if total_known < min_support:
            continue
        top_rel = max(known, key=known.get) if known else None
        conf = known[top_rel] / total_known if top_rel is not None else 0.0
        rows.append({
            'rule': f'{REL_NAMES[r1]}(X,Y) ^ {REL_NAMES[r2]}(Y,Z)',
            'predicts': REL_NAMES[top_rel],
            'support_known_pairs': total_known,
            'support_no_candidate_pair': dist.get(None, 0),
            'confidence': round(conf, 4),
        })
    rows.sort(key=lambda r: -r['support_known_pairs'])
    return rows


results = {}
graphs = {}
for city in ['sin', 'tor', 'sea', 'mel']:
    pl = load_city(city)
    out_e, in_e = build_graph(pl)
    graphs[city] = (pl, out_e, in_e)
    rs, n_paths = mine_rules(pl, out_e, in_e)
    summary = summarize(rs, min_support=20)
    results[city] = {'n_2hop_paths': n_paths, 'rules': summary}
    print(f'=== {city}: {n_paths} two-hop paths, {len(summary)} rules with support>=20 ===')
    for row in summary:
        print(f"  {row['rule']:45s} => {row['predicts']:10s} conf={row['confidence']:.3f} support={row['support_known_pairs']:5d} (no-pair={row['support_no_candidate_pair']})")
    print()

with open('results/mined_rules.json', 'w') as f:
    json.dump(results, f, indent=2)

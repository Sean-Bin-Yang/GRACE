"""Wall-clock speedup of the exact consistency solver over GTMiner's heuristic
refinement (repair + extend), on the cached cheap-tier test predictions. CPU
only, no model inference. Also re-prints the F1 columns of the paper's
solver table as a sanity check that the inputs match.

Reports THREE solver variants against the heuristic baseline:
  exact-brute : the old per-component exhaustive search (itertools.product),
                with NO size cutoff, so it stays exact on every component
                (matches what was actually reported before this script was
                updated) -- this is what "over 30x" was measured against.
  exact-branch: the new maximum-branching (Chu-Liu/Edmonds) solver
                (consistency.solve(method='exact')) -- same optimum,
                different algorithm.
  joint-branch: the new joint SAME_AS+INSIDE solver
                (consistency.solve(method='joint')).

Usage: python time_consistency_speedup.py [--repeats 7]
"""
import os, sys, json, copy, time, argparse, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'followup_vldb'))
import consistency
from refinement import extend, repair
from metrics import prf1

ap = argparse.ArgumentParser()
ap.add_argument('--repeats', type=int, default=7)
ap.add_argument('--out_json', default=None,
                help='also write per-city median times/speedups (branching vs heuristic) here')
args = ap.parse_args()
R = args.repeats
results = {}


def time_brute_force(y_raw, probs, ids, reps):
    import config
    inside, no_rel = config.relationships['INSIDE'], config.relationships['NO_RELATIONSHIP']
    ts = []
    for _ in range(reps):
        y = copy.deepcopy(y_raw)
        t0 = time.perf_counter()
        cand = [i for i in range(len(y)) if y[i] == inside]
        edges = [(ids[i][0], ids[i][1], probs[i]) for i in cand]
        kept = set()
        for positions in consistency._weakly_connected_components(edges):
            comp_edges = [edges[p] for p in positions]
            local_kept, _ = consistency._brute_force_optimal_indices(comp_edges)
            for l in local_kept:
                kept.add(positions[l])
        for pos, row in enumerate(cand):
            if pos not in kept:
                y[row] = no_rel
        ts.append(time.perf_counter() - t0)
    return y, ts


print(f"{'city':5s} {'noref':>7s} {'heur':>7s} {'brute':>7s} {'branch':>7s} {'joint':>7s} | "
      f"{'heur s':>8s} {'brute s':>9s} {'branch s':>9s} {'joint s':>9s} | "
      f"{'brute x':>8s} {'branch x':>9s}")
for city in ['sin', 'tor', 'sea', 'mel']:
    exp = json.load(open(f'phase_b_escalated_{city}.json'))
    y_true, y_raw, probs, ids = exp['test_true'], exp['test_pred_cheap'], exp['test_probs_cheap'], exp['ids']
    heur_t, branch_t, joint_t = [], [], []
    for _ in range(R):
        y = copy.deepcopy(y_raw)
        t0 = time.perf_counter(); repair(y, probs, ids); extend(y, ids); heur_t.append(time.perf_counter() - t0)
    f_heur = prf1(y, y_true)[2] * 100

    y_brute, brute_t = time_brute_force(y_raw, probs, ids, R)
    f_brute = prf1(y_brute, y_true)[2] * 100

    for _ in range(R):
        y = copy.deepcopy(y_raw)
        t0 = time.perf_counter(); consistency.solve(y, probs, ids, method='exact'); branch_t.append(time.perf_counter() - t0)
    f_branch = prf1(y, y_true)[2] * 100

    for _ in range(R):
        y = copy.deepcopy(y_raw)
        t0 = time.perf_counter(); consistency.solve(y, probs, ids, method='joint'); joint_t.append(time.perf_counter() - t0)
    f_joint = prf1(y, y_true)[2] * 100

    mh, mb, mbr, mj = st.median(heur_t), st.median(brute_t), st.median(branch_t), st.median(joint_t)
    results[city] = {'time_heuristic_s': mh, 'time_brute_s': mb, 'time_branch_s': mbr,
                     'speedup_branch': mh / mbr, 'f1_brute': f_brute, 'f1_branch': f_branch}
    print(f"{city:5s} {prf1(y_raw, y_true)[2]*100:7.2f} {f_heur:7.2f} {f_brute:7.2f} {f_branch:7.2f} {f_joint:7.2f} | "
          f"{mh:8.4f} {mb:9.4f} {mbr:9.4f} {mj:9.4f} | {mh/mb:7.1f}x {mh/mbr:8.1f}x")

if args.out_json:
    with open(args.out_json, 'w') as f:
        json.dump(results, f, indent=1)

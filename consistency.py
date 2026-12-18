import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import itertools
import networkx as nx
import config
from fast_branching import max_branching

# 'fast' (default): O(E log V) branching; 'networkx': nx.maximum_branching (original implementation)
BRANCHING_IMPL = os.environ.get('GRACE_BRANCHING', 'fast')


def _find(parent, x):
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        parent[x], x = root, parent[x]
    return root


def _union(parent, a, b):
    ra, rb = _find(parent, a), _find(parent, b)
    if ra != rb:
        parent[ra] = rb


def same_as_clusters(y_pred, ids):
    """Union-Find closure over predicted SAME_AS edges.

    Lemma: union-find maintains exactly the partition induced by the
    connected components of the graph formed by the union() calls, which
    for an edge set E is the reflexive-symmetric-transitive (equivalence)
    closure of E. So every entity in a returned cluster is guaranteed
    mutually SAME_AS-consistent, including pairs never directly predicted
    (e.g. a-b and b-c predicted implies a-c is inferred), unlike the local
    pairwise propagation in refinement.extend().
    """
    parent = {}
    for i in range(len(y_pred)):
        if y_pred[i] == config.relationships['SAME_AS']:
            a, b = ids[i]
            parent.setdefault(a, a)
            parent.setdefault(b, b)
            _union(parent, a, b)

    return {node: _find(parent, node) for node in parent}


def _is_acyclic(edge_triples):
    """edge_triples: iterable of (head, tail, weight)."""
    graph = {}
    for h, t, _ in edge_triples:
        graph.setdefault(h, []).append(t)

    WHITE, GRAY, BLACK = 0, 1, 2
    color = {}
    acyclic = True

    def dfs(u):
        nonlocal acyclic
        color[u] = GRAY
        for v in graph.get(u, []):
            state = color.get(v, WHITE)
            if state == WHITE:
                dfs(v)
            elif state == GRAY:
                acyclic = False
        color[u] = BLACK

    for node in list(graph.keys()):
        if not acyclic:
            break
        if color.get(node, WHITE) == WHITE:
            dfs(node)
    return acyclic


def _weakly_connected_components(edges):
    """Group (head, tail, weight) edges into components of *mutually
    interacting* decisions, for exact per-component optimization.

    Two edges only need to be solved jointly if they could ever conflict:
    either they share a head (direct out-degree<=1 competition), or they
    could co-occur on a cycle. A cycle can only pass through a tail t if t
    itself is also a head of some candidate edge (otherwise t is a dead
    end with no outgoing edge to continue the cycle). So edges whose tail
    is never a head elsewhere (e.g. many entities pointing at one popular
    AOI, with no edge going the other way) are independent decisions and
    must NOT be merged just because they share that tail — doing so would
    inflate component size with no real interaction, which is exactly what
    happened without this restriction (see eval_consistency.py logs:
    dozens of "fallback" components that were actually conflict-free stars
    around a popular AOI). Only union head/tail when the tail is itself an
    active head, which keeps components scoped to genuine interaction.
    """
    active_heads = set(h for h, t, w in edges)

    parent = {}
    for h in active_heads:
        parent.setdefault(h, h)
    for h, t, w in edges:
        if t in active_heads:
            _union(parent, h, t)

    comps = {}
    for pos, (h, t, w) in enumerate(edges):
        comps.setdefault(_find(parent, h), []).append(pos)
    return list(comps.values())


def _brute_force_optimal_indices(component_edges):
    """Exact solver for ONE weakly-connected component: exhaustively tries,
    for every head node present, each choice of at most one outgoing edge
    (or none), and returns the acyclic combination with maximum total
    weight. Exponential in the number of distinct heads in the component —
    only intended for small components (see resolve_inside_exact).

    Returns (chosen_local_indices: set[int], total_weight: float).
    """
    by_head = {}
    for idx, (h, t, w) in enumerate(component_edges):
        by_head.setdefault(h, []).append(idx)

    heads = list(by_head.keys())
    choice_sets = [by_head[h] + [None] for h in heads]

    best_weight = 0.0
    best_indices = set()
    for combo in itertools.product(*choice_sets):
        indices = set(i for i in combo if i is not None)
        chosen = [component_edges[i] for i in indices]
        if _is_acyclic(chosen):
            total = sum(w for _, _, w in chosen)
            if total > best_weight:
                best_weight = total
                best_indices = indices

    return best_indices, best_weight


def _branching_optimal_indices(component_edges):
    """Exact solver for ONE weakly-connected component via maximum-weight
    branching (Chu-Liu/Edmonds), used in place of _brute_force_optimal_indices.

    The out-degree(head)<=1 + acyclic problem solved here is, after reversing
    every edge, exactly the textbook maximum branching problem: select a
    maximum-weight edge subset with in-degree(node)<=1 everywhere and no
    cycles. (Reversal preserves acyclicity, and swaps the role of out-degree
    and in-degree at every node, so out-degree(h)<=1 for all h in the
    original graph <=> in-degree(h)<=1 for all h in the reversed graph.)
    Edmonds' algorithm solves maximum branching in O(VE) time, so unlike
    _brute_force_optimal_indices there is no size cutoff and no
    unguaranteed-optimal greedy fallback: every component is solved exactly.

    Returns (chosen_local_indices: set[int], total_weight: float).
    """
    if len(component_edges) == 1:
        # A singleton component has no other edge to conflict with (by
        # construction of _weakly_connected_components, anything sharing a
        # head or reachable on a cycle would already be in the same
        # component), so it is always kept -- skip the networkx call, which
        # matters because >99% of components in this dataset are singletons
        # and per-call graph-construction overhead would otherwise dominate.
        return {0}, component_edges[0][2]
    if BRANCHING_IMPL == 'networkx':
        G = nx.MultiDiGraph()
        for idx, (h, t, w) in enumerate(component_edges):
            G.add_edge(t, h, weight=w, orig_idx=idx)  # reversed edge: t -> h
        B = nx.maximum_branching(G, attr='weight', preserve_attrs=True)
        indices = {data['orig_idx'] for _, _, data in B.edges(data=True)}
    else:
        # O(E log V) Tarjan/Gabow et al. implementation (fast_branching.py); same optimum
        node = {}
        rev = [(node.setdefault(t, len(node)), node.setdefault(h, len(node)), w) for h, t, w in component_edges]
        indices = max_branching(len(node), rev)
    total = sum(component_edges[i][2] for i in indices)
    return indices, total


def _greedy_component_indices(component_edges):
    """Heuristic fallback for components too large to brute-force: keep
    each head's max-weight outgoing edge, then break any resulting cycle by
    dropping its minimum-weight edge. NOT guaranteed globally optimal — see
    test_consistency.py::test_greedy_is_not_always_optimal for a concrete
    counterexample where this loses to the exact solver."""
    by_head = {}
    for idx, (h, t, w) in enumerate(component_edges):
        if h not in by_head or w > component_edges[by_head[h]][2]:
            by_head[h] = idx

    kept = set(by_head.values())

    graph = {}
    idx_of_edge = {}
    for idx in kept:
        h, t, w = component_edges[idx]
        graph.setdefault(h, []).append(t)
        idx_of_edge[(h, t)] = idx

    WHITE, GRAY, BLACK = 0, 1, 2
    color = {}

    def break_cycle(path, closing_node):
        start = path.index(closing_node)
        cycle_nodes = path[start:] + [closing_node]
        cycle_indices = [
            idx_of_edge[(cycle_nodes[k], cycle_nodes[k + 1])]
            for k in range(len(cycle_nodes) - 1)
            if (cycle_nodes[k], cycle_nodes[k + 1]) in idx_of_edge
        ]
        if not cycle_indices:
            return
        weakest = min(cycle_indices, key=lambda i: component_edges[i][2])
        kept.discard(weakest)
        h, t, w = component_edges[weakest]
        graph[h].remove(t)

    def dfs(u, path):
        color[u] = GRAY
        path.append(u)
        for v in list(graph.get(u, [])):
            state = color.get(v, WHITE)
            if state == WHITE:
                dfs(v, path)
            elif state == GRAY:
                break_cycle(path, v)
        path.pop()
        color[u] = BLACK

    for node in list(graph.keys()):
        if color.get(node, WHITE) == WHITE:
            dfs(node, [])

    return kept


def resolve_inside_exact(y_pred, y_probs, ids, max_component_edges=None):
    """Global-optimum solver for the INSIDE consistency constraint.

    Claim: among all edge subsets satisfying out-degree(head) <= 1 for
    every head and overall acyclicity, this returns the one maximizing
    total confidence weight — restricted to weakly-connected components of
    the candidate-edge graph, which is exact because a node's edge choice
    in one component can never affect acyclicity or weight in a disjoint
    component, so the global optimum decomposes into independent
    per-component optima. Each component's optimum is found by maximum-
    weight branching (_branching_optimal_indices, Chu-Liu/Edmonds, O(VE)),
    which is exact for every component size — there is no cutoff and no
    unguaranteed-optimal fallback (earlier versions of this function used
    exhaustive per-component search with a size cutoff and a greedy
    fallback above it; `max_component_edges` is accepted and ignored for
    backward compatibility only).

    Modifies y_pred in place (drops edges not selected). Returns
    diagnostics; every component is now solved exactly, so
    `fallback_components` is always 0.
    """
    inside = config.relationships['INSIDE']
    no_rel = config.relationships['NO_RELATIONSHIP']

    candidate_idx = [i for i in range(len(y_pred)) if y_pred[i] == inside]
    edges = [(ids[i][0], ids[i][1], y_probs[i]) for i in candidate_idx]

    if not edges:
        return {
            'components': 0, 'exact_components': 0, 'fallback_components': 0,
            'total_weight_achieved': 0.0, 'edges_kept': 0, 'edges_dropped': 0,
        }

    components = _weakly_connected_components(edges)

    total_weight = 0.0
    kept_positions = set()

    for positions in components:
        comp_edges = [edges[p] for p in positions]
        local_kept, weight = _branching_optimal_indices(comp_edges)
        total_weight += weight
        for local_i in local_kept:
            kept_positions.add(positions[local_i])

    for pos, row_idx in enumerate(candidate_idx):
        if pos not in kept_positions:
            y_pred[row_idx] = no_rel

    return {
        'components': len(components),
        'exact_components': len(components),
        'fallback_components': 0,
        'total_weight_achieved': total_weight,
        'edges_kept': len(kept_positions),
        'edges_dropped': len(edges) - len(kept_positions),
    }


def resolve_same_as_inside_joint(y_pred, y_probs, ids):
    """Joint solver for SAME_AS-cluster identity and the INSIDE consistency
    constraint, replacing the two-stage "solve INSIDE, then patch with
    propagate_same_as_inside" pipeline with a single optimization.

    Formulation: every entity in a SAME_AS-equivalence cluster denotes the
    same physical place, so the cluster as a whole -- not each entity
    separately -- must satisfy out-degree<=1: all its members share one
    container decision. Contract each SAME_AS cluster (same_as_clusters,
    the union-find equivalence closure) to a single supernode, remap every
    candidate INSIDE edge (h, t, w) to (root(h), t, w), summing weights of
    edges that land on the same (root(h), t) pair (multiple cluster members
    independently predicting the same target is corroborating evidence, not
    a conflict), and solve the resulting graph to the global optimum with
    the same maximum-branching procedure as resolve_inside_exact.

    This is strictly the joint version of resolve_inside_exact: collapsing
    every singleton (non-equivalent) cluster to itself recovers exactly
    resolve_inside_exact's edge set and objective. It differs from
    resolve_inside_exact + propagate_same_as_inside in when clustering is
    applied -- before optimizing (so a cluster's target is chosen jointly,
    weighing all members' evidence at once) rather than after (where only
    the residual, still-unresolved cluster members are patched by a rule
    using the already-fixed choices of the resolved ones). Its scope is
    also narrower than the rule in one respect: it only ever activates a
    cluster's chosen target on candidate pairs that some member already had
    a predicted INSIDE edge to, so it cannot retarget a pair whose own
    predicted label was not INSIDE the way the rule can.

    Aggregation detail: the corroborating-evidence sum is taken across
    *distinct original heads* that land on the same (root(h), t) pair, not
    across raw rows -- if the same original head h has more than one
    candidate row for the same (h, t) (a literal duplicate candidate pair;
    rare but not absent from this dataset), only its best-weight row counts
    once, so a duplicate row cannot double an otherwise-unrelated
    prediction's weight. Two rows count as separate evidence only when they
    come from two different heads that SAME_AS placed in the same cluster
    -- the case this function exists to handle.

    Complexity: O(V) for the union-find closure plus O(VE) for the
    branching over the (at most V-node) contracted graph -- the same
    asymptotic complexity as resolve_inside_exact.

    Modifies y_pred in place. Returns diagnostics analogous to
    resolve_inside_exact's, plus same_as_clusters (cluster count) and
    edges_merged (candidate edges that shared a (root(h), t) pair after
    contraction, i.e. within-cluster corroborating evidence).
    """
    inside = config.relationships['INSIDE']
    no_rel = config.relationships['NO_RELATIONSHIP']
    clusters = same_as_clusters(y_pred, ids)

    candidate_idx = [i for i in range(len(y_pred)) if y_pred[i] == inside]
    if not candidate_idx:
        return {
            'components': 0, 'same_as_clusters': len(set(clusters.values())),
            'total_weight_achieved': 0.0, 'edges_kept': 0, 'edges_dropped': 0,
            'edges_merged': 0,
        }

    # remap each candidate edge's head to its cluster root; merge parallel
    # (root, t) edges by summing the *best row per distinct original head*
    # (so a literal duplicate candidate row cannot double-count), and
    # remember every original row index that contributed so all of them
    # can be resolved together.
    by_head = {}  # (root_h, t) -> {h: (best_w, best_row)}
    self_loops = 0
    for i in candidate_idx:
        h, t = ids[i]
        root_h = clusters.get(h, h)
        if root_h == t:
            self_loops += 1  # cluster already contains its own proposed target
            continue
        key = (root_h, t)
        slot = by_head.setdefault(key, {})
        if h not in slot or y_probs[i] > slot[h][0]:
            slot[h] = (y_probs[i], i)

    merged = {
        key: {'w': sum(w for w, _ in slot.values()), 'rows': [row for _, row in slot.values()]}
        for key, slot in by_head.items()
    }
    keys = list(merged.keys())
    edges = [(root_h, t, merged[k]['w']) for k, (root_h, t) in zip(keys, keys)]
    edges_merged = sum(len(merged[k]['rows']) - 1 for k in keys)

    components = _weakly_connected_components(edges)
    total_weight = 0.0
    kept_keys = set()
    for positions in components:
        comp_edges = [edges[p] for p in positions]
        local_kept, weight = _branching_optimal_indices(comp_edges)
        total_weight += weight
        for local_i in local_kept:
            kept_keys.add(keys[positions[local_i]])

    kept_rows = set()
    for k in kept_keys:
        kept_rows.update(merged[k]['rows'])

    for i in candidate_idx:
        if i not in kept_rows:
            y_pred[i] = no_rel

    return {
        'components': len(components),
        'same_as_clusters': len(set(clusters.values())),
        'total_weight_achieved': total_weight,
        'edges_kept': len(kept_rows),
        'edges_dropped': len(candidate_idx) - len(kept_rows),
        'edges_merged': edges_merged,
        'self_loops_dropped': self_loops,
    }


def resolve_inside(y_pred, y_probs, ids):
    """Greedy heuristic (kept for comparison/ablation against
    resolve_inside_exact): per-head max-weight edge, then break any
    resulting cycle by dropping its minimum-weight edge. This satisfies
    both constraints (out-degree<=1, acyclic) but is NOT guaranteed to
    maximize total confidence weight globally — see
    test_consistency.py::test_greedy_is_not_always_optimal.

    Modifies y_pred in place. Returns (multi_parent_removed, cycles_removed)
    edge-removal counts, for reporting KG-consistency violation counts.
    """
    inside = config.relationships['INSIDE']
    no_rel = config.relationships['NO_RELATIONSHIP']

    best_edge = {}
    multi_parent_removed = 0
    for i in range(len(y_pred)):
        if y_pred[i] != inside:
            continue
        head = ids[i][0]
        if head not in best_edge:
            best_edge[head] = i
        elif y_probs[i] > y_probs[best_edge[head]]:
            y_pred[best_edge[head]] = no_rel
            multi_parent_removed += 1
            best_edge[head] = i
        else:
            y_pred[i] = no_rel
            multi_parent_removed += 1

    graph = {}
    edge_index = {}
    for i in best_edge.values():
        if y_pred[i] != inside:
            continue
        h, t = ids[i]
        graph.setdefault(h, []).append(t)
        edge_index[(h, t)] = i

    WHITE, GRAY, BLACK = 0, 1, 2
    color = {}
    cycle_removed = 0

    def break_cycle(path, closing_node):
        nonlocal cycle_removed
        start = path.index(closing_node)
        cycle_nodes = path[start:] + [closing_node]
        cycle_edges = [
            edge_index[(cycle_nodes[k], cycle_nodes[k + 1])]
            for k in range(len(cycle_nodes) - 1)
            if (cycle_nodes[k], cycle_nodes[k + 1]) in edge_index
        ]
        if not cycle_edges:
            return
        weakest = min(cycle_edges, key=lambda idx: y_probs[idx])
        y_pred[weakest] = no_rel
        h, t = ids[weakest]
        graph[h].remove(t)
        cycle_removed += 1

    def dfs(u, path):
        color[u] = GRAY
        path.append(u)
        for v in list(graph.get(u, [])):
            state = color.get(v, WHITE)
            if state == WHITE:
                dfs(v, path)
            elif state == GRAY:
                break_cycle(path, v)
        path.pop()
        color[u] = BLACK

    for node in list(graph.keys()):
        if color.get(node, WHITE) == WHITE:
            dfs(node, [])

    return multi_parent_removed, cycle_removed


def count_inside_violations(y_pred, ids):
    """Diagnostic: count multi-parent and cycle violations in the raw
    (pre-solve) INSIDE predictions, for before/after reporting."""
    inside = config.relationships['INSIDE']
    parents = {}
    for i in range(len(y_pred)):
        if y_pred[i] == inside:
            h, t = ids[i]
            parents.setdefault(h, []).append(t)

    multi_parent = sum(1 for v in parents.values() if len(v) > 1)

    graph = {h: list(v) for h, v in parents.items()}
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {}
    cycles = 0

    def dfs(u):
        nonlocal cycles
        color[u] = GRAY
        for v in graph.get(u, []):
            state = color.get(v, WHITE)
            if state == WHITE:
                dfs(v)
            elif state == GRAY:
                cycles += 1
        color[u] = BLACK

    for node in list(graph.keys()):
        if color.get(node, WHITE) == WHITE:
            dfs(node)

    return multi_parent, cycles


def resolve_inside_quotient(y_pred, y_probs, ids, agg='sum'):
    """Identity-aware INSIDE resolution on the SAME_AS quotient graph.

    Every SAME_AS equivalence class (union-find closure) is one node of the
    quotient graph, on BOTH ends of a containment edge: a candidate INSIDE row
    (h, t) becomes the class edge ([h], [t]). Rows with [h] == [t] would make an
    entity contain itself and are dropped. Parallel rows between the same pair
    of classes are aggregated (agg='sum' or 'max' over the best row of each
    distinct (h, t) record pair), and maximum-weight branching on the quotient
    graph selects an optimal containment forest with at most one parent class
    per class and no cycles among classes (same reduction as
    resolve_inside_exact). Materialization: for a selected class edge (A, B),
    every record h in A keeps only its highest-weight row to some t in B, so the
    record-level graph also has out-degree <= 1 and inherits acyclicity.

    Modifies y_pred in place. Returns diagnostics.
    """
    inside = config.relationships['INSIDE']
    no_rel = config.relationships['NO_RELATIONSHIP']
    clusters = same_as_clusters(y_pred, ids)
    cls = lambda x: clusters.get(x, x)
    candidate_idx = [i for i in range(len(y_pred)) if y_pred[i] == inside]
    if not candidate_idx:
        return {'components': 0, 'total_weight_achieved': 0.0, 'edges_kept': 0,
                'edges_dropped': 0, 'self_loops_dropped': 0}
    best_pair = {}   # (h, t) -> (w, row)
    self_loops = 0
    for i in candidate_idx:
        h, t = ids[i]
        if cls(h) == cls(t):
            self_loops += 1
            continue
        if (h, t) not in best_pair or y_probs[i] > best_pair[(h, t)][0]:
            best_pair[(h, t)] = (y_probs[i], i)
    by_cls = {}
    for (h, t), (w, i) in best_pair.items():
        by_cls.setdefault((cls(h), cls(t)), []).append((w, i, h))
    keys = list(by_cls)
    agg_fn = {'sum': sum, 'max': max}[agg]
    edges = [(a, b, agg_fn(w for w, _, _ in by_cls[(a, b)])) for a, b in keys]
    components = _weakly_connected_components(edges)
    total_weight, kept_rows = 0.0, set()
    for positions in components:
        local_kept, weight = _branching_optimal_indices([edges[p] for p in positions])
        total_weight += weight
        for li in local_kept:
            best_by_head = {}
            for w, i, h in by_cls[keys[positions[li]]]:
                if h not in best_by_head or w > best_by_head[h][0]:
                    best_by_head[h] = (w, i)
            kept_rows.update(i for _, i in best_by_head.values())
    for i in candidate_idx:
        if i not in kept_rows:
            y_pred[i] = no_rel
    return {'components': len(components), 'total_weight_achieved': total_weight,
            'edges_kept': len(kept_rows), 'edges_dropped': len(candidate_idx) - len(kept_rows),
            'self_loops_dropped': self_loops}


def propagate_same_as_inside(y_pred, ids):
    """Rule-based (symbolic) propagation: SAME_AS(X,Y) ^ INSIDE(Y,Z) => INSIDE(X,Z).

    Motivation: unlike every text/confidence-based signal tried for the
    cross-city zero-shot transfer problem (self-
    training, cross-seed agreement, importance weighting, DANN all fail
    specifically on the most-shifted city), this composition rule is purely
    structural (SAME_AS is an equivalence relation; if X and Y are the same
    physical place, X's container is Y's container). A feasibility check
    against the benchmark ground truth found this rule holds with >=99.8%
    confidence in all 4 benchmark cities and *exactly* 100.0% (n=1220, zero
    exceptions) on Melbourne — the one city where the text/confidence-based
    signals collapse — making it a genuinely orthogonal signal, not a
    variant of a mechanism already shown not to transfer.

    Only fires for a head X that currently has NO resolved INSIDE edge of
    its own (never overrides an existing, independently-resolved edge), and
    only when the target candidate pair (X, Z) actually exists in `ids` (the
    rule can retarget a mispredicted/no_relationship pair, not invent a new
    one). This keeps out-degree<=1 satisfied by construction: each head
    receives at most one propagated edge, and never gains a second one on
    top of an edge it already had.

    Acyclicity is *not* automatically free (adding X->Z could in principle
    close a cycle if Z already reaches X through existing resolved edges),
    so each candidate propagation is additionally guarded by a reachability
    check before it is allowed to fire (see the corresponding proposition in the paper:
    propagate_same_as_inside preserves both consistency constraints by
    construction, not just empirically). Because out-degree<=1 already holds
    on the pre-propagation edge set, that set is a functional graph (each
    node has <=1 outgoing edge), so the reachability check is a single O(depth)
    pointer walk, not a full graph search.

    Call AFTER resolve_inside_exact/resolve_inside (so `inside_target` below
    reflects the already-consistency-solved INSIDE edges, not raw, possibly-
    conflicting predictions) and after any SAME_AS predictions are final
    (this function itself does not modify SAME_AS labels).

    Modifies y_pred in place. Returns the number of pairs retargeted.
    """
    inside = config.relationships['INSIDE']
    clusters = same_as_clusters(y_pred, ids)

    inside_target = {}
    for i in range(len(y_pred)):
        if y_pred[i] == inside:
            h, t = ids[i]
            inside_target[h] = t

    cluster_inside = {}
    for h, t in inside_target.items():
        root = clusters.get(h, h)
        cluster_inside[(root, t)] = True

    def creates_cycle(h, t):
        """True iff adding edge h->t would close a cycle, i.e. t already
        reaches h (t itself, or via following existing <=1-outgoing-edge-
        per-node edges)."""
        node = t
        seen = 0
        while True:
            if node == h:
                return True
            if node not in inside_target:
                return False
            node = inside_target[node]
            seen += 1
            if seen > len(inside_target) + 1:
                return True  # defensive: should be unreachable on an already-acyclic graph

    resolved_heads = set(inside_target.keys())
    propagated = 0
    for i in range(len(y_pred)):
        if y_pred[i] == inside:
            continue
        h, t = ids[i]
        if h in resolved_heads:
            continue
        root = clusters.get(h)
        if root is not None and (root, t) in cluster_inside and not creates_cycle(h, t):
            y_pred[i] = inside
            resolved_heads.add(h)
            propagated += 1

    return propagated


def solve(y_pred, y_probs, ids, method='exact', max_component_edges=None, same_as_inside_rule=False):
    """Global consistency pass: SAME_AS equivalence closure + INSIDE
    constraint enforcement (out-degree<=1 per head, acyclic).

    method='exact' (default): solves INSIDE alone to the true global optimum
    via per-component maximum-weight branching (resolve_inside_exact,
    Chu-Liu/Edmonds, O(VE)) — provably maximizes total confidence weight
    subject to the two constraints. SAME_AS clusters are not consulted by
    this method's own optimization; use same_as_inside_rule=True to patch
    unresolved cluster members afterward, or method='joint' to fold
    SAME_AS clustering into the optimization itself.
    method='joint': solves both constraints in a single optimization
    (resolve_same_as_inside_joint) by contracting each SAME_AS cluster to
    one supernode before running the same branching procedure, so a
    cluster's container is chosen jointly from all its members' evidence
    rather than resolved per-entity and patched afterward. same_as_inside_
    rule is ignored with this method (already subsumed).
    method='greedy': cheaper per-node-max + per-cycle-min-removal heuristic
    (resolve_inside) — satisfies the constraints but not guaranteed optimal;
    kept for ablation/comparison against the exact solver.

    same_as_inside_rule=False (default, preserves every previously-reported
    number in the paper unchanged): if True and method != 'joint',
    additionally applies propagate_same_as_inside() after INSIDE resolution
    — a symbolic rule, not part of the original Phase A/B pipeline, kept
    opt-in so existing results stay reproducible and this is reported as an
    explicit ablation against method='joint'.

    max_component_edges is accepted and ignored (backward compatibility
    only) — branching has no per-component size cutoff.
    """
    raw_multi_parent, raw_cycles = count_inside_violations(y_pred, ids)
    clusters = same_as_clusters(y_pred, ids)

    if method == 'exact':
        inside_diag = resolve_inside_exact(y_pred, y_probs, ids)
        propagated = propagate_same_as_inside(y_pred, ids) if same_as_inside_rule else 0
    elif method == 'joint':
        inside_diag = resolve_same_as_inside_joint(y_pred, y_probs, ids)
        propagated = 0
    elif method in ('quotient', 'quotient_max'):
        inside_diag = resolve_inside_quotient(y_pred, y_probs, ids, agg='max' if method == 'quotient_max' else 'sum')
        propagated = propagate_same_as_inside(y_pred, ids) if same_as_inside_rule else 0
    elif method == 'greedy':
        multi_parent_removed, cycle_removed = resolve_inside(y_pred, y_probs, ids)
        inside_diag = {'edges_dropped': multi_parent_removed + cycle_removed}
        propagated = propagate_same_as_inside(y_pred, ids) if same_as_inside_rule else 0
    else:
        raise ValueError(f'unknown method: {method!r} (expected "exact", "joint", "quotient", "quotient_max" or "greedy")')

    return {
        'method': method,
        'same_as_clusters': len(set(clusters.values())),
        'raw_inside_multi_parent': raw_multi_parent,
        'raw_inside_cycles': raw_cycles,
        **inside_diag,
        'same_as_inside_rule_propagated': propagated,
    }

"""Regression tests for consistency.py's exact solvers.

Run: python test_consistency.py

Covers:
  1. _branching_optimal_indices matches the old exhaustive
     _brute_force_optimal_indices on 3000 random small components (random
     seed fixed for reproducibility) -- the correctness check behind
     replacing exhaustive search with Chu-Liu/Edmonds maximum branching.
  2. The branching result always satisfies both consistency constraints
     (out-degree(head)<=1, acyclic).
  3. resolve_inside_exact is deterministic and idempotent on re-application.
  4. resolve_same_as_inside_joint: collapsing every SAME_AS cluster to a
     singleton (i.e. no SAME_AS predictions at all) recovers exactly
     resolve_inside_exact's edge set -- the joint solver's defining
     property (it generalizes the non-joint one).
  5. A concrete counterexample where per-node-greedy is NOT globally
     optimal but the exact/branching solver is (regression for the
     "greedy is not always optimal" claim the paper makes).
"""
import itertools
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import consistency


def test_branching_matches_brute_force(trials=3000, seed=0):
    rng = random.Random(seed)
    for trial in range(trials):
        n_nodes = rng.randint(2, 7)
        nodes = [f"n{i}" for i in range(n_nodes)]
        pairs = list(itertools.permutations(nodes, 2))
        rng.shuffle(pairs)
        n_edges = rng.randint(1, min(14, len(pairs)))
        edges = [(h, t, round(rng.uniform(0.01, 1.0), 3)) for h, t in pairs[:n_edges]]

        brute_idx, brute_w = consistency._brute_force_optimal_indices(edges)
        branch_idx, branch_w = consistency._branching_optimal_indices(edges)

        assert abs(brute_w - branch_w) < 1e-6, (
            f"trial {trial}: brute={brute_w} branch={branch_w} edges={edges}"
        )
        chosen = [edges[i] for i in branch_idx]
        heads = [h for h, t, w in chosen]
        assert len(heads) == len(set(heads)), f"trial {trial}: out-degree>1 in {chosen}"
        assert consistency._is_acyclic(chosen), f"trial {trial}: cycle in {chosen}"
    print(f"  ok: branching == brute force on {trials} random components")


def test_resolve_inside_exact_deterministic():
    ids = [("a", "b"), ("a", "c"), ("b", "c"), ("c", "a"), ("d", "e")]
    y_pred = [config.relationships["INSIDE"]] * len(ids)
    probs = [0.9, 0.5, 0.8, 0.3, 0.99]

    y1 = list(y_pred)
    d1 = consistency.resolve_inside_exact(y1, probs, ids)
    y2 = list(y_pred)
    d2 = consistency.resolve_inside_exact(y2, probs, ids)
    assert y1 == y2 and d1 == d2, "resolve_inside_exact is not deterministic"

    # idempotent: re-solving an already-consistent assignment changes nothing
    y3 = list(y1)
    consistency.resolve_inside_exact(y3, probs, ids)
    assert y3 == y1, "resolve_inside_exact is not idempotent"
    print("  ok: resolve_inside_exact deterministic and idempotent")


def test_joint_recovers_exact_without_same_as():
    rng = random.Random(1)
    seen = set()
    ids, probs = [], []
    for _ in range(200):
        h, t = f"n{rng.randint(0,15)}", f"n{rng.randint(0,15)}"
        if h == t or (h, t) in seen:
            continue
        seen.add((h, t))
        ids.append((h, t))
        probs.append(round(rng.uniform(0.01, 1.0), 3))
    inside = config.relationships["INSIDE"]
    y_pred = [inside] * len(ids)  # no SAME_AS predictions at all

    y_exact = list(y_pred)
    consistency.resolve_inside_exact(y_exact, probs, ids)
    y_joint = list(y_pred)
    consistency.resolve_same_as_inside_joint(y_joint, probs, ids)
    assert y_exact == y_joint, "joint solver should match exact when no SAME_AS clusters exist"
    print("  ok: joint solver recovers resolve_inside_exact with no SAME_AS clusters")


def test_greedy_is_not_always_optimal():
    """Star + heavier alternative: greedy takes each head's own best edge
    first and only fixes cycles, so it can miss a globally better
    acyclic combination that requires a head to take its second-best edge.
    a->b (0.9) and b->a (0.85) is a 2-cycle; greedy breaks it by dropping
    the weaker (b->a, 0.85), keeping only a->b (total 0.9). But c->b (0.95)
    conflicts with a->b at head... no shared head, so both stand -- the
    exact optimum keeps a->b, b->a is broken by the cycle either way.
    Use the textbook counterexample instead: greedy always takes each
    head's single best edge, but sometimes that specific combination is the
    only acyclic option -- to show greedy < exact, weight a 2-cycle so
    breaking the OTHER edge sacrifices less total weight than greedy's
    default (drop the min-weight edge in the cycle) manages when a third,
    non-cyclic edge depends on which one is dropped."""
    # a->b and b->a form a cycle (mutual). c->a is a third edge available
    # only if b->a is dropped is irrelevant (different head); the real
    # trap: greedy fixes head 'a' to its best edge a->b (0.6) before ever
    # looking at the cycle test, but the globally optimal acyclic set keeps
    # a->c (0.55) + b->a (0.99) instead of a->b (0.6) + nothing for b.
    ids = [("a", "b"), ("a", "c"), ("b", "a")]
    probs = [0.60, 0.55, 0.99]
    inside = config.relationships["INSIDE"]
    y_pred = [inside] * len(ids)

    y_greedy = list(y_pred)
    consistency.resolve_inside(y_greedy, probs, ids)
    kept_greedy = {ids[i] for i in range(len(ids)) if y_greedy[i] == inside}
    w_greedy = sum(probs[i] for i in range(len(ids)) if y_greedy[i] == inside)

    y_exact = list(y_pred)
    consistency.resolve_inside_exact(y_exact, probs, ids)
    kept_exact = {ids[i] for i in range(len(ids)) if y_exact[i] == inside}
    w_exact = sum(probs[i] for i in range(len(ids)) if y_exact[i] == inside)

    assert w_exact > w_greedy, (
        f"expected exact ({w_exact}, {kept_exact}) to beat greedy ({w_greedy}, {kept_greedy})"
    )
    print(f"  ok: greedy={w_greedy:.2f} {kept_greedy}  <  exact={w_exact:.2f} {kept_exact}")


if __name__ == "__main__":
    for fn in [
        test_branching_matches_brute_force,
        test_resolve_inside_exact_deterministic,
        test_joint_recovers_exact_without_same_as,
        test_greedy_is_not_always_optimal,
    ]:
        print(fn.__name__)
        fn()
    print("all tests passed")

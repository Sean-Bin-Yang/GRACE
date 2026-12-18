"""Maximum-weight branching in O(E log V): Tarjan's contraction algorithm for the optimum
arborescence (Tarjan 1977; Gabow, Galil, Spencer, Tarjan 1986) with lazy mergeable
(leftist) heaps of incoming edges and a rollback union-find for the contractions, followed
by the standard expansion step that recovers the chosen edges.


Used by consistency._branching_optimal_indices in place of networkx.maximum_branching,
which copies the graph at every contraction (the 18K-node component of E13 took 399 s and
19 GB with it)."""


def max_branching(n, edges):
    """n: number of nodes (0..n-1); edges: list of (a, b, w) for a directed edge a -> b.
    Returns the set of indices of edges forming a maximum-weight branching (in-degree <= 1,
    no cycles)."""
    m = len(edges)
    r = n
    # heap node i < m is real edge i; heap node m + v is the root edge (r, v)
    tot = m + n
    A = [0] * tot; B = [0] * tot; W = [0.0] * tot
    L = [-1] * tot; R = [-1] * tot; D = [0.0] * tot; RK = [1] * tot

    def prop(x):
        d = D[x]
        if d:
            W[x] += d
            if L[x] >= 0: D[L[x]] += d
            if R[x] >= 0: D[R[x]] += d
            D[x] = 0.0

    def merge(a, b):
        # iterative leftist-heap merge (min-heap on W, lazy additive deltas)
        if a < 0: return b
        if b < 0: return a
        stack = []
        while a >= 0 and b >= 0:
            prop(a); prop(b)
            if W[b] < W[a]: a, b = b, a
            stack.append(a)
            a, b = R[a], b
        rest = a if a >= 0 else b
        for x in reversed(stack):
            R[x] = rest
            l = L[x]
            if (RK[l] if l >= 0 else 0) < (RK[rest] if rest >= 0 else 0):
                L[x], R[x] = rest, l
            RK[x] = (RK[R[x]] + 1) if R[x] >= 0 else 1
            rest = x
        return rest

    heap = [-1] * (n + 1)
    for i, (a, b, w) in enumerate(edges):
        if w <= 0 or a == b:
            continue
        A[i], B[i], W[i] = a, b, -float(w)
        heap[b] = merge(heap[b], i)
    for v in range(n):
        k = m + v
        A[k], B[k], W[k] = r, v, 0.0
        heap[v] = merge(heap[v], k)

    # rollback union-find (union by size, no path compression)
    uf = [-1] * (n + 1); hist = []

    def find(x):
        while uf[x] >= 0: x = uf[x]
        return x

    def join(a, b):
        a, b = find(a), find(b)
        if a == b: return False
        if uf[a] > uf[b]: a, b = b, a
        hist.append((a, uf[a])); hist.append((b, uf[b]))
        uf[a] += uf[b]; uf[b] = a
        return True

    seen = [-1] * (n + 1); seen[r] = r
    inn = [-1] * (n + 1)
    Q = [0] * (n + 1); path = [0] * (n + 1)
    cycs = []
    for s in range(n + 1):
        u, qi = s, 0
        while seen[u] < 0:
            e = heap[u]
            prop(e)
            w = W[e]
            D[e] -= w; prop(e)          # subtract the chosen weight from all of u's in-edges
            heap[u] = merge(L[e], R[e])
            Q[qi] = e; path[qi] = u; qi += 1; seen[u] = s
            u = find(A[e])
            if seen[u] == s:            # cycle: contract it into one node
                cyc = -1; end = qi; t = len(hist)
                while True:
                    qi -= 1; x = path[qi]
                    cyc = merge(cyc, heap[x])
                    if not join(u, x): break
                u = find(u); heap[u] = cyc; seen[u] = -1
                cycs.append((u, t, Q[qi:end]))
        for i in range(qi):
            inn[find(B[Q[i]])] = Q[i]
    for u, t, comp in reversed(cycs):   # expand contractions, most recent first
        while len(hist) > t:
            x, v = hist.pop(); uf[x] = v
        in_edge = inn[u]
        for e in comp:
            inn[find(B[e])] = e
        inn[find(B[in_edge])] = in_edge
    return {inn[v] for v in range(n) if 0 <= inn[v] < m}

#!/usr/bin/env python3
"""Offline certificates for the Slot A report. Python 3.8+, standard library."""

import argparse
import ast
import base64
import hashlib
import lzma
import struct
from collections import Counter
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, factorial
from pathlib import Path
from random import Random


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x -= b


pop = getattr(int, "bit_count", lambda x: bin(x).count("1"))


def rank2(cols):
    piv = {}
    for x in cols:
        while x:
            p = x.bit_length()
            if p not in piv:
                piv[p] = x
                break
            x ^= piv[p]
    return len(piv)


def h_from_f(f):
    r = len(f) - 1
    return tuple(
        sum((-1) ** (j - i) * comb(r - i, j - i) * f[i] for i in range(j + 1))
        for j in range(r + 1)
    )


@lru_cache(None)
def powers(n, d):
    if n == 1:
        return ((d,),)
    return tuple((i,) + m for i in range(d + 1) for m in powers(n - 1, d - i))


@lru_cache(maxsize=20000)
def divisors(m):
    return frozenset(product(*(range(x + 1) for x in m)))


def layers(ideal, d):
    c = Counter(map(sum, ideal))
    return tuple(c[j] for j in range(d + 1))


def close(tops):
    return frozenset().union(*(divisors(m) for m in tops))


def families(h, candidates):
    d = len(h) - 1
    for top in combinations(candidates, h[-1]):
        ideal = close(top)
        if layers(ideal, d) == h:
            yield ideal


def incidences(paths):
    used = shared = 0
    for p in paths:
        shared |= used & p
        used |= p
    base = tuple(1 + pop(p & (used ^ shared)) for p in paths)
    return base, shared


def red_rows(paths, shared):
    return tuple(
        sum(1 << j for j, p in enumerate(paths) if p & (1 << v)) for v in bits(shared)
    )


@lru_cache(maxsize=100000)
def binary_dual_h(k, sorted_rows):
    """H of the dual of a spanning rank-k row multiset; None for a live node."""
    if len(sorted_rows) < k or rank2(sorted_rows) < k:
        return None
    d = len(sorted_rows) - k
    if d == 0:
        return (1,)
    f = [0] * (d + 1)
    for i in range(d + 1):
        for complement in combinations(sorted_rows, len(sorted_rows) - i):
            if rank2(complement) == k:
                f[i] += 1
    return h_from_f(f)


def binary_node(paths):
    b, shared = incidences(paths)
    if len(paths) < 3 or pop(shared) < len(paths):
        return b, None
    rows = tuple(sorted(red_rows(paths, shared)))
    return b, binary_dual_h(len(paths), rows)


def restrictions(S, base, deg, nodes):
    tests = []
    for k in range(1, len(S)):
        for pos in combinations(range(len(S)), k):
            T = tuple(S[i] for i in pos)
            lo, h = nodes[T]
            delta = tuple(v - base[i] for v, i in zip(lo, pos))
            if sum(delta) <= deg:
                tests.append((T, pos, delta, h))
    return tests


def compatible(m, tests, ideals, only_live=False):
    for T, pos, gap, h in tests:
        off = tuple(m[i] - v for i, v in zip(pos, gap))
        if min(off) >= 0:
            if h is None or (not only_live and off not in ideals[T]):
                return False
    return True


def graphic_search(paths, limit=None):
    """A constructed family is a proof. Greedy failures are distinguished from local impossibility."""
    r = max((p.bit_length() for p in paths), default=0)
    nodes, ideals = {}, {}
    for k in range(1, min(len(paths), max(0, r - 1)) + 1):
        for S in combinations(range(len(paths)), k):
            b, h = binary_node(tuple(paths[i] for i in S))
            nodes[S] = b, h
            if h is None:
                continue
            d = len(h) - 1
            if d == 0:
                ideals[S] = frozenset({(0,) * k})
                continue
            tests = restrictions(S, b, d, nodes)
            options = [m for m in powers(k, d) if compatible(m, tests, ideals)]
            if limit is not None and comb(len(options), h[-1]) > limit:
                return "budget", S
            ideal = next(families(h, options), None)
            if ideal is None:
                live = [m for m in powers(k, d) if compatible(m, tests, {}, True)]
                if limit is not None and comb(len(live), h[-1]) > limit:
                    return "undecided", S
                hard = next(families(h, live), None) is None
                return ("impossible" if hard else "undecided"), S
            ideals[S] = ideal
    return "good", ()


def graph_edges(edges):
    return tuple(sorted(set(tuple(sorted(e)) for e in edges)))


def dfs_tree(n, edges, root=0, order=None):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    priority = list(range(n)) if order is None else order
    seen, out = set(), []

    def visit(u):
        seen.add(u)
        for v in sorted(adj[u], key=priority.index):
            if v not in seen:
                out.append(tuple(sorted((u, v))))
                visit(v)

    visit(root)
    check(len(out) == n - 1, "disconnected DFS input")
    return tuple(out)


def tree_paths(n, edges, tree):
    adj = [[] for _ in range(n)]
    for i, (u, v) in enumerate(tree):
        adj[u].append((v, 1 << i))
        adj[v].append((u, 1 << i))
    masks = {0: 0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v, b in adj[u]:
            if v not in masks:
                masks[v] = masks[u] ^ b
                stack.append(v)
    check(len(masks) == n and len(tree) == n - 1, "invalid tree")
    return tuple(masks[u] ^ masks[v] for u, v in edges)


def rooted_graph(n, edges, tree, parallel=False, limit=None):
    red = tuple(e for e in edges if e not in tree) + (tuple(tree) if parallel else ())
    return graphic_search(tree_paths(n, red, tree), limit)


def petersen(m, step):
    return graph_edges(
        [(i, (i + 1) % m) for i in range(m)]
        + [(i, i + m) for i in range(m)]
        + [(i + m, m + (i + step) % m) for i in range(m)]
    )


def named_graphs():
    g4 = graph_edges(
        [(0, j) for j in (1, 2, 3)]
        + [(1 + j % 3, 4 + j) for j in range(8)]
        + [(3 + j, 4 + j) for j in range(1, 8)]
    )
    graphs = [
        ("G4", 12, g4),
        ("K8", 8, graph_edges(combinations(range(8), 2))),
        ("K44", 8, graph_edges(product(range(4), range(4, 8)))),
        ("cube", 8, graph_edges((i, i ^ (1 << j)) for i in range(8) for j in range(3))),
        ("Petersen", 10, petersen(5, 2)),
        ("prism6", 12, petersen(6, 1)),
        ("GP(7,2)", 14, petersen(7, 2)),
        (
            "wheel9",
            9,
            graph_edges(
                [(0, i) for i in range(1, 9)] + [(i, 1 + i % 8) for i in range(1, 9)]
            ),
        ),
        (
            "bicone9",
            9,
            graph_edges(
                [(0, 1)]
                + [(u, v) for v in range(2, 9) for u in (0, 1)]
                + [(i, i + 1) for i in range(2, 8)]
            ),
        ),
    ]
    for n in range(8, 15):
        es = list(combinations(range(n), 2))
        sample = Random(8000 + n).sample(es, n // 2)
        graphs.append(
            (
                "sample" + str(n),
                n,
                graph_edges([(i, (i + 1) % n) for i in range(n)] + sample),
            )
        )
    return graphs


# A simple rank-three geometry is specified by its lines of size at least three.
def point_signatures(n, lines):
    return tuple(tuple(sorted(pop(b) for b in lines if b & (1 << v))) for v in range(n))


def collinear_triples(lines):
    return frozenset(
        sum(1 << i for i in t) for b in lines for t in combinations(bits(b), 3)
    )


def isomorphic_points(sig, triples, other_sig, other_triples):
    """Incrementally extend a signature-preserving bijection, checking all triples."""
    if Counter(sig) != Counter(other_sig):
        return False
    choices = [tuple(j for j, s in enumerate(other_sig) if s == a) for a in sig]
    order = sorted(range(len(sig)), key=lambda i: len(choices[i]))
    assigned = []

    def visit(k, used):
        if k == len(sig):
            return True
        i = order[k]
        for j in choices[i]:
            if used & (1 << j):
                continue
            if all(
                (((1 << i) | (1 << a) | (1 << b)) in triples)
                == (((1 << j) | (1 << c) | (1 << d)) in other_triples)
                for (a, c), (b, d) in combinations(assigned, 2)
            ):
                assigned.append((i, j))
                if visit(k + 1, used | (1 << j)):
                    return True
                assigned.pop()
        return False

    return visit(0, 0)


def simple_planes():
    levels = {3: [()]}
    for n in range(3, 8):
        buckets = {}
        for lines in levels[n]:
            all_lines = list(lines)
            all_lines += [
                p
                for u, v in combinations(range(n), 2)
                for p in [(1 << u) | (1 << v)]
                if not any((a & p) == p for a in lines)
            ]

            def extensions(start, used, picked):
                yield (
                    tuple(a for a in lines if a not in picked)
                    + tuple(a | (1 << n) for a in picked)
                )
                for i in range(start, len(all_lines)):
                    a = all_lines[i]
                    if not a & used:
                        yield from extensions(i + 1, used | a, picked + (a,))

            for new in extensions(0, 0, ()):
                sig = point_signatures(n + 1, new)
                triples = collinear_triples(new)
                bucket = buckets.setdefault(tuple(sorted(sig)), [])
                if not any(
                    isomorphic_points(sig, triples, osig, ot) for _, osig, ot in bucket
                ):
                    bucket.append((tuple(sorted(new)), sig, triples))
        levels[n + 1] = [a for bucket in buckets.values() for a, _, _ in bucket]
    return levels


def compositions(total, n):
    if n == 1:
        yield (total,)
    else:
        for i in range(1, total - n + 2):
            for a in compositions(total - i, n - 1):
                yield (i,) + a


def dual_plane_rank(mask, lines):
    n = pop(mask)
    if n <= 2:
        return n
    return 2 if any((mask & b) == mask for b in lines) else 3


def triple_nodes(lines, pts, dual_basis):
    """pts are the five primal basis positions in the dual simplification (-1 = loop)."""
    B = dual_basis
    bmask = sum(1 << x for x in B)
    paths = tuple(
        sum(
            1 << j
            for j, x in enumerate(pts)
            if x >= 0 and dual_plane_rank((bmask ^ (1 << b)) | (1 << x), lines) == 3
        )
        for b in B
    )
    nodes = {}
    for k in (1, 2, 3):
        for S in combinations(range(3), k):
            base, sh = incidences(tuple(paths[i] for i in S))
            common = bmask ^ sum(1 << B[i] for i in S)
            shared = tuple(1 << pts[j] for j in bits(sh))
            span = common
            for p in shared:
                span |= p
            h = None
            if dual_plane_rank(span, lines) == 3:
                d = len(shared) - k
                f = [0] * (d + 1)
                for z in range(d + 1):
                    for comp in combinations(shared, len(shared) - z):
                        span = common
                        for p in comp:
                            span |= p
                        if dual_plane_rank(span, lines) == 3:
                            f[z] += 1
                h = h_from_f(f)
            nodes[S] = base, h
    return nodes, paths


STRATA3 = tuple(s for k in (1, 2, 3) for s in combinations(range(3), k))


@lru_cache(None)
def local_triple(record):
    nodes = dict(zip(STRATA3, record))
    S = (0, 1, 2)
    base, h = nodes[S]
    if h is None:
        return "live"
    pairs = [T for T in STRATA3 if len(T) == 2 and nodes[T][1] is not None]
    choices = []
    for T in pairs:
        b, ht = nodes[T]
        d = len(ht) - 1
        tests = restrictions(T, b, d, nodes)
        ys = [m for m in powers(2, d) if compatible(m, tests, {})]
        choices.append(tuple(families(ht, ys)))
    check(all(choices), "dead pair has no admissible fibre")
    tests = restrictions(S, base, len(h) - 1, nodes)
    for chosen in product(*choices):
        ideals = dict(zip(pairs, chosen))
        ys = [m for m in powers(3, len(h) - 1) if compatible(m, tests, ideals)]
        if next(families(h, ys), None) is not None:
            return "good"
    return "impossible"


ACTIVE_TRIPLES = set()


def triple_census(verbose=False):
    levels = simple_planes()
    counts, bad = Counter(), {}
    for n, planes in levels.items():
        for lines in planes:
            for B in combinations(range(n), 3):
                if dual_plane_rank(sum(1 << x for x in B), lines) < 3:
                    continue
                for length in range(n, 9):
                    for weights in compositions(length, n):
                        pts = tuple(
                            v
                            for v, w in enumerate(weights)
                            for _ in range(w - int(v in B))
                        ) + (-1,) * (8 - length)
                        nodes, paths = triple_nodes(lines, pts, B)
                        status = local_triple(tuple(nodes[S] for S in STRATA3))
                        h = nodes[(0, 1, 2)][1]
                        counts[status, None if h is None else len(h) - 1] += 1
                        if h is not None and len(h) > 1:
                            ACTIVE_TRIPLES.add(tuple(nodes[S] for S in STRATA3))
                        if status == "impossible":
                            sig = tuple(
                                (s, w, int(i in B))
                                for i, (s, w) in enumerate(
                                    zip(point_signatures(n, lines), weights)
                                )
                            )
                            key = (8 - length, tuple(sorted(sig)))
                            group = bad.setdefault(key, [])
                            triples = collinear_triples(lines)
                            if not any(
                                isomorphic_points(sig, triples, osig, ot)
                                for osig, ot, *_ in group
                            ):
                                group.append(
                                    (sig, triples, lines, B, weights, paths, nodes)
                                )
    failures = [x for group in bad.values() for x in group]
    if verbose:
        for _, _, lines, B, w, paths, nodes in failures:
            print("bad triple", lines, B, w, paths, [nodes[S] for S in STRATA3])
    return tuple(map(len, levels.values())), counts, failures


STRATA4 = tuple(s for k in range(1, 5) for s in combinations(range(4), k))
INDEX4 = {t: i for i, t in enumerate(STRATA4)}
BAD3 = (
    ((5,), None),
    ((5,), None),
    ((5,), None),
    ((2, 2), None),
    ((2, 2), None),
    ((2, 2), None),
    ((1, 1, 1), (1, 3, 2)),
)


def permutation_plan(sets, p):
    index = {t: i for i, t in enumerate(sets)}
    plan = []
    for s in sets:
        ids = tuple(p[i] for i in s)
        t = tuple(sorted(ids))
        plan.append((index[t], tuple(t.index(a) for a in ids)))
    return tuple(plan)


@lru_cache(10000)
def permute_base(entry, indices):
    b, h = entry
    return tuple(b[i] for i in indices), h


def transport_record(rec, plan):
    return tuple(permute_base(rec[j], perm) for j, perm in plan)


@lru_cache(4000)
def sorted_plans(weights):
    k = len(weights)
    sets = STRATA3 if k == 3 else STRATA4
    return tuple(
        permutation_plan(sets, p)
        for p in permutations(range(k))
        if tuple(weights[i] for i in p) == tuple(sorted(weights))
    )


def projected_record(nodes, T):
    return tuple(
        nodes[tuple(T[i] for i in u)]
        for k in range(1, len(T) + 1)
        for u in combinations(range(len(T)), k)
    )


@lru_cache(15000)
def small_face(rec, k):
    return greedy_face(rec, k)


def greedy_face(rec, k):
    sets = {2: STRATA3[:2] + ((0, 1),), 3: STRATA3, 4: STRATA4}[k]
    nodes = dict(zip(sets, rec))
    S = sets[-1]
    b, h = nodes[S]
    if h is None:
        return frozenset()
    if len(h) == 1:
        return frozenset({(0,) * k})
    ideals = {}
    for T in sets[:-1]:
        if nodes[T][1] is None:
            continue
        value = small_face(projected_record(nodes, T), len(T))
        if value is None:
            return None
        ideals[T] = value
    d = len(h) - 1
    tests = restrictions(S, b, d, nodes)
    opts = [m for m in reversed(powers(k, d)) if compatible(m, tests, ideals)]
    return next(families(h, opts), None)


def audit_rank5_triples():
    sizes, counts, bad = triple_census()
    check(sizes == (1, 2, 4, 9, 23, 68) and len(bad) == 1, "rank-three plane catalogue")
    check(
        counts
        == {
            ("live", None): 3410,
            ("good", 0): 1220,
            ("good", 1): 4072,
            ("good", 2): 6584,
            ("impossible", 2): 28,
        },
        "marked dual frames",
    )
    _, _, _, _, _, paths, nodes = bad[0]
    check(
        tuple(nodes[T] for T in STRATA3) == BAD3 and paths == (15, 23, 27),
        "rooted obstruction",
    )
    records = set()
    for rec in ACTIVE_TRIPLES:
        weights = tuple(x[0][0] for x in rec[:3])
        for plan in sorted_plans(weights):
            records.add(transport_record(rec, plan))
    bad_rules = {rec for rec in records if small_face(rec, 3) is None}
    check(
        len(records) == 1772 and bad_rules == {BAD3}, "simultaneous ordered triple rule"
    )
    check(
        any(
            all(a[0] == (6,) for a in z[:3]) and z[-1][1] == (1, 1, 1)
            for z in ACTIVE_TRIPLES
        ),
        "full-support overlap control",
    )
    print(
        "Rank-five triples",
        sizes,
        "marked frames",
        sum(counts.values()),
        "ordered positive-rank records",
        len(records),
        "obstructed records",
        len(bad_rules),
        flush=True,
    )


def quad_census(blob):
    masks4 = [sum(1 << i for i in q) for q in combinations(range(9), 4)]
    subs = {s: tuple(t for t in range(s + 1) if s & t == t) for s in range(512)}
    size = list(map(pop, range(512)))
    positions = {m: tuple(bits(m)) for m in range(512)}
    exchange = {
        s: [
            [(511 ^ s) ^ (1 << b) | (1 << i) for b in positions[511 ^ s]]
            for i in positions[s]
        ]
        for s in masks4
    }
    short = {
        s: [
            (t | (1 << b), 48 + size[t])
            for t in subs[s]
            if size[t] in (1, 2)
            for b in positions[511 ^ s]
        ]
        for s in masks4
    }

    def describe(rank, S, paths):
        out = []
        for face in STRATA4:
            ps = tuple(paths[i] for i in face)
            b, sh = incidences(ps)
            used = 0
            for p in ps:
                used |= p
            unique = (used ^ sh) | sum(1 << S[i] for i in face)
            h = None
            if rank[unique] == 48 + size[unique]:
                d = size[sh] - len(face)
                f = [0] * (d + 1)
                for a in subs[sh]:
                    if rank[unique | a] == 48 + size[unique] + size[a]:
                        f[size[a]] += 1
                h = h_from_f(f)
            out.append((b, h))
        return tuple(out)

    roots = orders = 0
    raw = Counter()
    for start in range(0, len(blob), 512):
        rank = blob[start : start + 512]
        for sm in masks4:
            bm = 511 ^ sm
            if rank[sm] != 52 or rank[bm] != 53:
                continue
            if not any(rank[t] == v for t, v in short[sm]):
                continue
            B = positions[bm]
            ps = tuple(
                sum(1 << b for b, u in zip(B, one) if rank[u] == 53)
                for one in exchange[sm]
            )
            if incidences(ps)[1] != bm:
                continue
            roots += 1
            raw[describe(rank, positions[sm], ps)] += 1
    records = set()
    for rec, count in raw.items():
        plans = sorted_plans(tuple(x[0][0] for x in rec[:4]))
        orders += count * len(plans)
        records.update(transport_record(rec, p) for p in plans)
    failed = 0
    for rec in records:
        if greedy_face(rec, 4) is None:
            nodes = dict(zip(STRATA4, rec))
            check(
                any(
                    projected_record(nodes, T) == BAD3
                    for T in combinations(range(4), 3)
                ),
                "quartet without an obstructing triple failed",
            )
            failed += 1
    check(
        (roots, orders, len(records), failed) == (124106, 806565, 141459, 50),
        "rank-five quartet census",
    )
    print(
        "Rank-five quartets",
        "rooted",
        roots,
        "orders",
        orders,
        "records",
        len(records),
        "inherited failures",
        failed,
        flush=True,
    )


def catalogue_projection(path):
    masks = [sum(1 << i for i in t) for t in combinations(range(9), 3)]
    digest = hashlib.sha256()
    out = bytearray()
    total = r5 = 0
    with open(path, "rb") as stream:
        for line in stream:
            digest.update(line)
            total += 1
            if len(line) == 513 and line[-2] == 53:
                r5 += 1
                if any(line[t] < 51 for t in masks):
                    out.extend(line[:-1])
    check(
        (total, r5) == (385370, 190214)
        and digest.hexdigest()
        == "38afc036f42c0ae981354f4cdfd79f2f42b3e57ba1eb5c1ffa9838d33e9399dd",
        "public catalogue fingerprint",
    )
    return bytes(out)


def normal(v):
    lead = next((x for x in v if x), 1)
    return tuple((x * lead) % 3 for x in v)


vectors = sorted({normal(v) for v in product(range(3), repeat=5) if any(v)})
index = {v: i for i, v in enumerate(vectors)}
su = [sum((1 << j) for j, x in enumerate(v) if x) for v in vectors]


@lru_cache(None)
def field_rank(mat):
    piv = {}
    for c in mat:
        v = c
        for p in sorted(piv):
            a = v[p]
            if a:
                v = tuple((x - a * y) % 3 for x, y in zip(v, piv[p]))
        if any(v):
            p = next(i for i, x in enumerate(v) if x)
            piv[p] = normal(v)
    return len(piv)


@lru_cache(100000)
def field_h(k, rows):
    if len(rows) < k or field_rank(rows) < k:
        return None
    d = len(rows) - k
    if not d:
        return (1,)
    return h_from_f(
        [
            sum(field_rank(a) == k for a in combinations(rows, len(rows) - i))
            for i in range(d + 1)
        ]
    )


@lru_cache(250000)
def fnode(C):
    paths = tuple(su[i] for i in C)
    base, sh = incidences(paths)
    k = len(C)
    if k == 1 or pop(sh) < k:
        return base, None
    rows = tuple(sorted(normal(tuple(vectors[i][j] for i in C)) for j in bits(sh)))
    return base, field_h(k, rows)


def orbit_maps():
    return [
        tuple(
            index[normal(tuple(v[j] * e % 3 for j, e in zip(p, sign)))] for v in vectors
        )
        for p in permutations(range(5))
        for sign in product((1, 2), repeat=5)
        if sign[0] == 1
    ]


def orbit_reps(k, maps):
    cs = [[comb(i, j) for i in range(121)] for j in range(1, k + 1)]
    seen = bytearray(comb(121, k))
    c = 0
    if k == 4:
        a1, a2, a3, a4 = cs
        for a, b, c, d in combinations(range(121), 4):
            idx = a1[a] + a2[b] + a3[c] + a4[d]
            if seen[idx]:
                continue
            yield a, b, c, d
            for g in maps:
                i, j, l, m = sorted((g[a], g[b], g[c], g[d]))
                seen[a1[i] + a2[j] + a3[l] + a4[m]] = 1
    else:
        a1, a2, a3 = cs
        for a, b, c in combinations(range(121), 3):
            if seen[a1[a] + a2[b] + a3[c]]:
                continue
            yield a, b, c
            for g in maps:
                i, j, l = sorted((g[a], g[b], g[c]))
                seen[a1[i] + a2[j] + a3[l]] = 1
    check(all(seen), "orbit cover")


def make_rec(C):
    return tuple(
        fnode(tuple(C[i] for i in S))
        for k in range(1, len(C) + 1)
        for S in combinations(range(len(C)), k)
    )


def ternary_audit():
    maps = orbit_maps()
    check(
        len(set(maps)) == 1920 and all(len(set(g)) == 121 for g in maps),
        "ternary coordinate action",
    )
    for k, target in [(3, (451, 208, 443)), (4, (7022, 3125, 11445))]:
        total = active = orders = 0
        for rep in orbit_reps(k, maps):
            total += 1
            b, h = fnode(rep)
            if h is None or len(h) == 1:
                continue
            active += 1
            for C in permutations(rep):
                ws = tuple(pop(su[i]) for i in C)
                if ws != tuple(sorted(ws)):
                    continue
                rec = make_rec(C)
                value = greedy_face(rec, k)
                check(
                    value is not None and layers(value, len(h) - 1) == h,
                    "ternary template",
                )
                orders += 1
        check((total, active, orders) == target, "ternary orbit census")
        print("Ternary", k, "columns", target, flush=True)


def binary_lattice(r):
    universe = (1 << (1 << r)) - 1
    levels = [[1]]
    links = []
    for k in range(r):
        nxt = {}
        rows = []
        for W in levels[-1]:
            others = universe ^ W
            w = list(bits(W))
            neighbors = []
            while others:
                v = (others & -others).bit_length() - 1
                coset = sum(1 << (v ^ a) for a in w)
                U = W | coset
                ix = nxt.setdefault(U, len(nxt))
                neighbors.append((ix, coset))
                others ^= coset
            rows.append(neighbors)
        levels.append(list(nxt))
        links.append(rows)
    return levels, links


@lru_cache(200000)
def growth(x, j):
    if x == 0:
        return 0
    s = 0
    for b in range(j, 0, -1):
        if x == 0:
            break
        lo = b
        hi = b + 1
        while comb(hi, b) <= x:
            hi *= 2
        while hi - lo > 1:
            mid = (hi + lo) // 2
            if comb(mid, b) <= x:
                lo = mid
            else:
                hi = mid
        x -= comb(lo, b)
        s += comb(lo + 1, b + 1)
    return s


@lru_cache(100000)
def h_and_g(f):
    h = h_from_f(f)
    return h, (1,) + tuple(y - x for x, y in zip(h, h[1:]))


@lru_cache(100000)
def good_g(g):
    return min(g) >= 0 and all(
        y <= growth(x, j) for j, (x, y) in enumerate(zip(g[1:], g[2:]), 1)
    )


def nested(missing, links):
    childf = [(1,)]
    childg = [(1,)]
    for k in reversed(range(len(links))):
        d = len(links) - k
        rows = links[k]
        flevel = []
        glevel = []
        for row in rows:
            coeff = [(i, (1 << k) - pop(c & missing)) for i, c in row]
            f = [1]
            for j in range(1, d + 1):
                a = sum(w * childf[i][j - 1] for i, w in coeff)
                q, rem = divmod(a, j)
                check(rem == 0, "unordered independent extensions")
                f.append(q)
            h, g = h_and_g(tuple(f))
            if (
                h[-1] <= 0
                or not good_g(g)
                or any(x > y for i, w in coeff if w for x, y in zip(childg[i], g))
            ):
                return False, k, h, g
            flevel.append(tuple(f))
            glevel.append(g)
        childf, childg = flevel, glevel
    return True, h


def complement_cover():
    raw = unpack(ORBIT_BLOB)
    levels = []
    off = 0
    for k in range(32):
        n = int.from_bytes(raw[off : off + 2], "little")
        off += 2
        lev = struct.unpack_from("<" + "I" * n, raw, off)
        off += 4 * n
        check(
            len(set(lev)) == n and all(pop(a) == k and a < 1 << 31 for a in lev),
            "complement representatives",
        )
        levels.append(lev)
    check(levels[0] == (0,) and levels[-1] == ((1 << 31) - 1,), "cover endpoints")
    transitions = 0

    @lru_cache(None)
    def linear(images):
        check(rank2(images) == 5 and max(images) < 32, "invertible transport")
        vals = [0]
        for v in images:
            vals.extend([u ^ v for u in vals])
        return vals

    for i, lev in enumerate(levels[:-1]):
        for a in lev:
            for v in range(1, 32):
                b = 1 << (v - 1)
                if a & b:
                    continue
                idx = raw[off]
                g = linear(tuple(raw[off + 1 : off + 6]))
                off += 6
                image = sum(1 << (g[u + 1] - 1) for u in bits(a | b))
                check(image == levels[i + 1][idx], "incorrect extension image")
                transitions += 1
    check(
        off == len(raw) and transitions == 21266 and sum(map(len, levels)) == 1372,
        "cover completeness",
    )
    return tuple(a << 1 for lev in levels for a in lev)


def dense_rank_six():
    lev, links = binary_lattice(6)
    check(list(map(len, lev)) == [1, 63, 651, 1395, 651, 63, 1], "binary flat lattice")
    holes = complement_cover()
    for m in holes:
        res = nested(m, links)
        check(res[0], "hyperplane-hole lift failed")
    # Full-rank sets of <=9 holes. Send six of them to the units, then
    # quotient the at most three other columns by permutations of the six rows.
    other = set()
    units = tuple(1 << i for i in range(6))
    for t in range(4):
        for rows in combinations_with_replacement(range(1 << t), 6):
            cols = tuple(
                sum(1 << i for i, x in enumerate(rows) if x >> j & 1) for j in range(t)
            )
            if len(set(cols)) != len(cols) or any(pop(x) < 2 for x in cols):
                continue
            other.add(sum(1 << x for x in units + cols))
    for m in other:
        check(nested(m, links)[0], "full-rank small complement lift")
    print(
        "Rank-six dense lifts",
        len(holes),
        "hyperplane representatives and",
        len(other),
        "full-rank complement templates",
        "PG",
        nested(0, links)[1],
        "AG",
        nested((1 << 32) - 2, links)[1],
        flush=True,
    )


def dominated(a):
    full = (1 << len(a)) - 1
    for v, x in enumerate(a):
        if x == full:
            return True
        for u, w in combinations(bits(x & ~(1 << v)), 2):
            if x | a[u] | a[w] == full:
                return True
    return False


def bi(a):
    full = (1 << len(a)) - 1
    for u in range(len(a)):
        g = full ^ (1 << u)
        s = g & -g
        while True:
            t = s
            for v in bits(s):
                s |= a[v] & g
            if s == t:
                break
        if s != g:
            return False
    return True


def encode(a, order):
    n = len(a)
    return sum(
        1 << (v * (v - 1) // 2 + u)
        for v in range(1, n)
        for u in range(v)
        if a[order[v]] >> order[u] & 1
    )


@lru_cache(80000)
def canonical(a):
    """Equitable refinement and exact individualization."""
    n = len(a)

    def search(parts):
        while True:
            new = []
            for group in parts:
                cells = {}
                for i in bits(group):
                    sig = tuple(pop(a[i] & g) for g in parts)
                    cells.setdefault(sig, 0)
                    cells[sig] |= 1 << i
                new.extend(cells[k] for k in sorted(cells))
            if len(new) == len(parts):
                break
            parts = new
        if len(parts) == n:
            return encode(a, [g.bit_length() - 1 for g in parts])
        _, j, z = min((pop(g), j, g) for j, g in enumerate(parts) if pop(g) > 1)
        vals = []
        used = []
        for v in bits(z):
            if any((a[v] ^ a[u]) & ~((1 << v) | (1 << u)) == 0 for u in used):
                continue
            used.append(v)
            vals.append(search(parts[:j] + [1 << v, z ^ (1 << v)] + parts[j + 1 :]))
        return min(vals)

    return search([(1 << n) - 1])


def adjacency(n, es):
    a = [1 << i for i in range(n)]
    for u, v in es:
        a[u] |= 1 << v
        a[v] |= 1 << u
    return tuple(a)


def asedges(a):
    return tuple((u, v) for v in range(len(a)) for u in range(v) if a[v] >> u & 1)


def unlabelled_trees(n):
    trees = [(1,)]
    for v in range(1, n):
        out = {}
        for a in trees:
            for u in range(v):
                b = list(a) + [(1 << v) | (1 << u)]
                b[u] |= 1 << v
                key = canonical(tuple(b))
                out[key] = tuple(b)
        trees = list(out.values())
    return trees


def nondominated(n):
    level = {canonical(a): a for a in unlabelled_trees(n) if not dominated(a)}
    residual = set()
    total = 0
    while level:
        total += len(level)
        nextlevel = {}
        for a in level.values():
            if bi(a):
                residual.add(canonical(a))
            for u, v in combinations(range(n), 2):
                if a[u] & (1 << v):
                    continue
                b = list(a)
                b[u] |= 1 << v
                b[v] |= 1 << u
                b = tuple(b)
                if not dominated(b):
                    code = canonical(b)
                    nextlevel[code] = b
        level = nextlevel
    return total, residual


def graph_bound():
    for n, host_data, expected in [(8, HOST8, (343, 67)), (9, HOST9, (7264, 1646))]:
        total, pending = nondominated(n)
        check((total, len(pending)) == expected, "connected graph cover count")
        for _, tree, red in host_data:
            es = tree + red
            check(
                rooted_graph(n, es, tree, parallel=True)[0] == "good",
                "incorrect rooted host",
            )
            for k in range(1, len(red) + 1):
                for keep in combinations(red, k):
                    a = adjacency(n, tree + keep)
                    if bi(a):
                        pending.discard(canonical(a))
        check(not pending, "uncovered biconnected graph")
        print("Graphic cover", n, expected, len(host_data), flush=True)


def dfs_admissible(n, edges, tree):
    adj = adjacency(n, tree)
    for r in range(n):
        anc = {r: 1 << r}
        q = [r]
        for u in q:
            for v in bits(adj[u]):
                if v not in anc:
                    anc[v] = anc[u] | (1 << v)
                    q.append(v)
        if all((anc[u] & (1 << v)) or (anc[v] & (1 << u)) for u, v in edges):
            return True
    return False


def dfs_residual():
    bad_trees = [
        ((0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (4, 6)),
        tuple((i, i + 1) for i in range(6)),
    ]
    bad = {canonical(adjacency(7, t)) for t in bad_trees}
    level = {canonical(adjacency(7, t)): adjacency(7, t) for t in bad_trees}
    labeled = 0
    stats = Counter()
    while level:
        nxt = {}
        for a in level.values():
            E = asedges(a)
            aut = sum(
                all(
                    bool(a[u] & (1 << v)) == bool(a[p[u]] & (1 << p[v]))
                    for u, v in combinations(range(7), 2)
                )
                for p in permutations(range(7))
            )
            labeled += factorial(7) // aut
            stats["graphs"] += 1
            for tree in combinations(E, 6):
                if rank2((1 << u) ^ (1 << v) for u, v in tree) != 6:
                    continue
                if dfs_admissible(7, E, tree):
                    check(
                        rooted_graph(7, E, tree, parallel=True)[0] == "good",
                        "residual DFS",
                    )
                    stats["DFS trees"] += 1
                    stats["labelled DFS pairs"] += factorial(7) // aut
            for e in combinations(range(7), 2):
                if e in E:
                    continue
                G = E + (e,)
                if all(
                    canonical(adjacency(7, t)) in bad
                    for t in combinations(G, 6)
                    if rank2((1 << u) ^ (1 << v) for u, v in t) == 6
                ):
                    b = adjacency(7, G)
                    nxt[canonical(b)] = b
        level = nxt
    check(labeled == 12960, "labelled residual count")
    print("Seven-vertex residuals", labeled, dict(stats), flush=True)


def heawood_graph():
    return graph_edges(
        (p - 1, 6 + l) for p in range(1, 8) for l in range(1, 8) if pop(p & l) % 2 == 0
    )


def symmetries(es):
    dest = {e: i for i, e in enumerate(es)}
    maps = []
    for a, b, c in permutations(range(1, 8), 3):
        if rank2((a, b, c)) < 3:
            continue
        lin = [0, a, b, a ^ b, c, a ^ c, b ^ c, a ^ b ^ c]
        dual = [
            next(
                x
                for x in range(8)
                if all(pop(i & l) % 2 == pop(lin[i] & x) % 2 for i in range(1, 8))
            )
            for l in range(8)
        ]
        p = tuple(v - 1 for v in lin[1:]) + tuple(6 + v for v in dual[1:])
        for p in (p, tuple((i + 7) % 14 for i in p)):
            maps.append(tuple(1 << dest[tuple(sorted((p[u], p[v])))] for u, v in es))
    return maps


class CNF:
    def __init__(self):
        self.cl = []
        self.n = 0

    def var(self):
        self.n += 1
        return self.n

    def clause(self, *lits):
        if any(x is True for x in lits):
            return
        self.cl.append([x for x in lits if x is not False])

    def count(self, xs, h):
        if h > len(xs) // 2:
            h = len(xs) - h
            xs = [-x for x in xs]
        if h == 0:
            for x in xs:
                self.clause(-x)
            return
        if h < 0:
            self.clause()
            return

        def neg(x):
            return not x if isinstance(x, bool) else -x

        prev = [True] + [False] * (h + 1)
        for i, x in enumerate(xs):
            nex = [True]
            for j in range(1, h + 2):
                if j > i + 1:
                    nex.append(False)
                    continue
                a, b = prev[j], prev[j - 1]
                p = self.var()
                self.clause(neg(a), p)
                self.clause(neg(b), -x, p)
                self.clause(-p, a, b)
                self.clause(-p, a, x)
                nex.append(p)
            prev = nex
        self.clause(prev[h])
        self.clause(neg(prev[h + 1]))


def problem(paths, maxk=None, node_fn=binary_node):
    n = len(paths)
    nodes = {}
    vars = {}
    cn = CNF()
    core = {}
    for k in range(1, min(maxk or n, n) + 1):
        for S in combinations(range(n), k):
            b, h = node_fn(tuple(paths[i] for i in S))
            nodes[S] = b, h
            if h is None:
                continue
            d = len(h) - 1
            tests = restrictions(S, b, d, nodes)
            cand = []
            for m in powers(k, d):
                if compatible(m, tests, vars) and all(
                    a <= v for a, v in zip(layers(divisors(m), d), h)
                ):
                    if h[-1] > 1 or layers(divisors(m), d) == h:
                        cand.append(m)
            full = sorted(close(cand), key=lambda m: (sum(m), m))
            vars[S] = {m: cn.var() for m in full}
            ids = vars[S]
            core[S] = cand
            for m, v in ids.items():
                for i, a in enumerate(m):
                    if a:
                        cn.clause(-v, ids[m[:i] + (a - 1,) + m[i + 1 :]])
                if sum(m) < d:
                    cn.clause(
                        -v,
                        *(
                            ids[u]
                            for i, a in enumerate(m)
                            for u in [m[:i] + (a + 1,) + m[i + 1 :]]
                            if u in ids
                        ),
                    )
                for T, pos, gap, ht in tests:
                    off = tuple(m[i] - q for i, q in zip(pos, gap))
                    if min(off) >= 0:
                        if ht is None or off not in vars[T]:
                            cn.clause(-v)
                        else:
                            cn.clause(-v, vars[T][off])
            for j, amount in enumerate(h):
                cn.count([v for m, v in ids.items() if sum(m) == j], amount)
    return cn, vars


def certify_rup(cnf, proof):
    """Verify each learned clause by contradiction under its negation.

    Moving a watch never changes its clause. Backtracking removes only
    temporary truth assignments and retains all original or verified clauses.
    """
    from collections import defaultdict

    values = [0] * (cnf.n + 1)
    watches = defaultdict(list)
    trail = []
    head = 0

    def truth(lit):
        val = values[abs(lit)]
        return val if lit > 0 else -val

    def assign(lit):
        val = truth(lit)
        if val == 0:
            values[abs(lit)] = 1 if lit > 0 else -1
            trail.append(lit)
        return val >= 0

    def add(clause):
        if any(truth(lit) > 0 for lit in clause):
            return True
        c = [lit for lit in dict.fromkeys(clause) if truth(lit) == 0]
        if not c:
            return False
        if len(c) == 1:
            return assign(c[0])
        watches[c[0]].append(c)
        watches[c[1]].append(c)
        return True

    def propagate():
        nonlocal head
        while head < len(trail):
            false_lit = -trail[head]
            head += 1
            bucket = watches[false_lit]
            i = 0
            while i < len(bucket):
                clause = bucket[i]
                if clause[0] != false_lit:
                    clause[0], clause[1] = clause[1], clause[0]
                other = clause[1]
                if truth(other) > 0:
                    i += 1
                    continue
                dest = next(
                    (j for j in range(2, len(clause)) if truth(clause[j]) >= 0), None
                )
                if dest is not None:
                    clause[0], clause[dest] = clause[dest], false_lit
                    watches[clause[0]].append(clause)
                    bucket[i] = bucket[-1]
                    bucket.pop()
                else:
                    if not assign(other):
                        return False
                    i += 1
        return True

    def check_clause(clause, label):
        for lit in clause:
            check(type(lit) is int and 1 <= abs(lit) <= cnf.n, label)

    for c in cnf.cl:
        check_clause(c, "invalid CNF literal")
    consistent = all(add(c) for c in cnf.cl) and propagate()
    for c in proof:
        check_clause(c, "invalid RUP proof literal")
        if not consistent:
            break
        checkpoint = len(trail)
        compatible_assumptions = all(assign(-x) for x in c)
        check(not compatible_assumptions or not propagate(), "invalid RUP proof")
        for lit in trail[checkpoint:]:
            values[abs(lit)] = 0
        del trail[checkpoint:]
        head = checkpoint
        consistent = add(c) and propagate()
    check(not consistent, "fibre clauses did not yield contradiction")


def _check_index_subset(indices, limit, label, exact_len=None):
    check(
        isinstance(indices, (tuple, list))
        and all(type(i) is int and 0 <= i < limit for i in indices)
        and len(set(indices)) == len(indices)
        and (exact_len is None or len(indices) == exact_len),
        label,
    )


def heawood_audit():
    E = heawood_graph()
    group = symmetries(E)
    check(
        len(set(group)) == 336 and all(len(set(g)) == 21 for g in group),
        "Heawood edge automorphisms",
    )
    hard, learned, extra = HEAW_CERT
    seen = set()

    def frame(rem):
        _check_index_subset(rem, 21, "Heawood omitted-edge indices", exact_len=8)
        mask = sum(1 << i for i in rem)
        check(mask not in seen, "repeated tree representative")
        t = tuple(e for i, e in enumerate(E) if not mask >> i & 1)
        check(len(t) == 13, "Heawood spanning-tree edge count")
        paths = tree_paths(14, tuple(E[i] for i in rem), t)
        seen.update(sum(g[i] for i in rem) for g in group)
        return paths

    for rem, S in hard:
        p = frame(rem)
        _check_index_subset(S, len(p), "Heawood live-only subset")
        ps = tuple(p[i] for i in S)
        k = len(ps)
        ns = {
            t: binary_node(tuple(ps[i] for i in t))
            for j in range(1, k + 1)
            for t in combinations(range(k), j)
        }
        T = tuple(range(k))
        b, h = ns[T]
        tests = restrictions(T, b, len(h) - 1, ns)
        opts = [m for m in powers(k, len(h) - 1) if compatible(m, tests, {}, True)]
        check(next(families(h, opts), None) is None, "live-only certificate")
    for rem, S, k, proof in learned:
        p = frame(rem)
        _check_index_subset(S, len(p), "Heawood RUP subset")
        cn, _ = problem(tuple(p[i] for i in S), k)
        certify_rup(cn, proof)
    rem, unit, S, k, proof = extra[0]
    p = frame(rem)
    check(type(unit) is int and 0 <= unit < 13, "Heawood doubled unit index")
    winning_orbit = {sum(g[i] for i in rem) for g in group}
    check(
        len(seen) == 50421
        and len(hard) == 155
        and len(learned) == 10
        and len(extra) == 1,
        "all Heawood tree orbits",
    )
    # The matrix-tree count is independently checked by a cofactor determinant.
    check(spanning_tree_count(14, E) == len(seen), "Kirchhoff completeness")
    nodes = {}
    ideals = {}
    for j in range(1, 9):
        for t in combinations(range(8), j):
            b, h = binary_node(tuple(p[i] for i in t))
            nodes[t] = b, h
            if h is None:
                check(t not in HEAW_GOOD, "fibre on live stratum")
                continue
            tops = HEAW_GOOD[t]
            d = len(h) - 1
            F = close(tops)
            check(
                all(sum(m) == d and len(m) == j for m in tops) and layers(F, d) == h,
                "Heawood positive shape",
            )
            tests = restrictions(t, b, d, nodes)
            check(
                all(compatible(m, tests, ideals) for m in F),
                "Heawood positive divisibility",
            )
            ideals[t] = F
    P = p + (1 << unit,)
    _check_index_subset(S, len(P), "Heawood doubled RUP subset")
    cn, _ = problem(tuple(P[i] for i in S), k)
    certify_rup(cn, proof)
    print(
        "Heawood trees",
        len(seen),
        "orbits",
        len(hard) + len(learned) + 1,
        "good trees",
        len(winning_orbit),
        "doubled good trees",
        0,
        flush=True,
    )


def spanning_tree_count(n, edges):
    a = [[0] * (n - 1) for _ in range(n - 1)]
    for u, v in edges:
        if u < n - 1:
            a[u][u] += 1
        if v < n - 1:
            a[v][v] += 1
        if max(u, v) < n - 1:
            a[u][v] -= 1
            a[v][u] -= 1
    prev = 1
    for k in range(n - 2):
        pivot = a[k][k]
        check(pivot != 0, "singular graph Laplacian pivot")
        for i in range(k + 1, n - 1):
            for j in range(k + 1, n - 1):
                z = a[i][j] * pivot - a[i][k] * a[k][j]
                q, rem = divmod(z, prev)
                check(rem == 0, "nonintegral Bareiss step")
                a[i][j] = q
        prev = pivot
    return a[-1][-1]


def check_positive(paths, data):
    nodes = {}
    ideals = {}
    for k in range(1, len(paths) + 1):
        for S in combinations(range(len(paths)), k):
            b, h = binary_node(tuple(paths[i] for i in S))
            nodes[S] = b, h
            if h is None:
                check(S not in data, "live positive certificate")
                continue
            d = len(h) - 1
            tops = ((0,) * k,) if d == 0 and S not in data else data[S]
            ideal = close(tops)
            check(
                all(len(m) == k and sum(m) == d for m in tops)
                and layers(ideal, d) == h,
                "positive fibre layers",
            )
            tests = restrictions(S, b, d, nodes)
            check(
                all(compatible(m, tests, ideals) for m in ideal),
                "positive fibre compatibility",
            )
            ideals[S] = ideal


def benchmark_graphs():
    statuses = []
    named = named_graphs()
    check(len(named) == len(GRAPH_BENCH), "graph benchmark count")
    for (name, n, E), (key, diagnosis, tree) in zip(named, GRAPH_BENCH):
        check(name == key, "graph benchmark order")
        t = dfs_tree(n, E)
        p = tree_paths(n, tuple(e for e in E if e not in t), t)
        st, S = diagnosis
        if st == "good":
            check(graphic_search(p)[0] == "good", "DFS positive")
        elif st == "impossible":
            _check_index_subset(S, len(p), "DFS obstruction subset")
            ps = tuple(p[i] for i in S)
            k = len(ps)
            T = tuple(range(k))
            ns = {
                u: binary_node(tuple(ps[i] for i in u))
                for j in range(1, k + 1)
                for u in combinations(T, j)
            }
            b, h = ns[T]
            tests = restrictions(T, b, len(h) - 1, ns)
            opts = [a for a in powers(k, len(h) - 1) if compatible(a, tests, {}, True)]
            check(next(families(h, opts), None) is None, "DFS local obstruction")
        elif name in NAMED_EXTRA:
            tag, ids, k, proof = NAMED_EXTRA[name]
            check(tag in ("negative", "positive"), "invalid NAMED_EXTRA tag")
            if tag == "negative":
                _check_index_subset(ids, len(p), "DFS negative subset")
                pp = tuple(p[i] for i in ids)
                cn, _ = problem(pp, k)
                certify_rup(cn, proof)
                st = "impossible"
            else:
                _check_index_subset(ids, len(p), "DFS positive permutation", exact_len=len(p))
                pp = tuple(p[i] for i in ids)
                check_positive(pp, proof)
                st = "good"
        else:
            raise RuntimeError(f"unhandled benchmark status for {name}: {st}")
        edge_set = set(E)
        if tree:
            check(
                len(tree) == n - 1 and len(set(tree)) == n - 1 and set(tree) <= edge_set,
                "alternative tree edge validation",
            )
            check(rooted_graph(n, E, tree)[0] == "good", "alternative tree")
        elif name == "GP(7,2)" and "GP positive" in NAMED_EXTRA:
            t, w = NAMED_EXTRA["GP positive"]
            check(
                len(t) == n - 1 and len(set(t)) == n - 1 and set(t) <= edge_set,
                "GP alternative tree edge validation",
            )
            check_positive(tree_paths(n, tuple(e for e in E if e not in t), t), w)
        statuses.append((name, st))
    print("Specified DFS tests", statuses, flush=True)


def forest_h(edges):
    cols = tuple((1 << u) ^ (1 << v) for u, v in edges)
    r = rank2(cols)
    return h_from_f(
        [sum(rank2(c) == k for c in combinations(cols, k)) for k in range(r + 1)]
    )


def polynomial(ideal):
    return layers(ideal, max(map(sum, ideal)))


def pointed_sum(D1, C1, D2, C2):
    def columns(C):
        out = {}
        for m in C:
            out[m[:-1]] = max(out.get(m[:-1], -1), m[-1])
        return out

    cols1, cols2 = columns(C1), columns(C2)
    check(set(cols1) <= D1 and set(cols2) <= D2, "port slice escapes deletion ideal")
    result = set()
    for u in D1:
        for v in D2:
            a, b = cols1.get(u, -1), cols2.get(v, -1)
            height = (a + b + 1) if a >= 0 and b >= 0 else max(a, b)
            for j in range(height + 1):
                result.add(u + v + (j,))
    return frozenset(result)


def checked_pure(I):
    d = max(map(sum, I))
    return close(m for m in I if sum(m) == d) == I


def sums_audit():
    p = (0, 1)
    left = list(combinations(range(4), 2))
    D = forest_h([e for e in left if e != p])
    C = forest_h(
        [(0 if u == 1 else u, 0 if v == 1 else v) for u, v in left if (u, v) != p]
    )
    for d in families(D, powers(D[1], len(D) - 1)):
        for c in families(C, powers(C[1], len(C) - 1)):
            if all(m[:-1] in d for m in c):
                break
        else:
            continue
        break
    else:
        raise RuntimeError("pointed K4 missing")
    I = pointed_sum(d, c, d, c)
    predicted = forest_h(
        [e for e in left + list(combinations((0, 1, 4, 5), 2)) if e != p]
    )
    check(checked_pure(I) and polynomial(I) == predicted, "two-sum ideal")
    tri = list(combinations(range(3), 2))
    left = [(i, 3) for i in range(3)] + [(0, 3)]
    out = []
    for marked in (0, 1):
        right = [(i, 4) for i in range(3)] + [(marked, 4)]

        def states(es):
            out = Counter()
            for k in range(len(es) + 1):
                for s in combinations(es, k):
                    span = {0}
                    for u, v in s:
                        p = (1 << u) ^ (1 << v)
                        if p in span:
                            break
                        span |= {x ^ p for x in span}
                    else:
                        out[k, frozenset(span & {0, 3, 5, 6})] += 1
            return out

        f = [0] * 5
        for (i, a), u in states(left).items():
            for (j, b), v in states(right).items():
                if a & b == {0}:
                    f[i + j] += u * v
        h = forest_h(left + right)
        check(h_from_f(f) == h, "triangle boundary states")
        out.append(h)
    check(out[0] != out[1], "triangle identification should matter")
    print("Pointed K4", D, C, "2-sum", predicted, "triangle gluings", out, flush=True)


def series_and_path_checks():
    """Check the path obstruction and a uniform subdivision by forest counts."""
    tree = tuple((j, j + 1) for j in range(6))
    red = ((0, 3), (3, 6), (1, 6), (0, 5))
    paths = tree_paths(7, red, tree)
    nodes = {
        q: binary_node(tuple(paths[i] for i in q))
        for k in range(1, 5)
        for q in combinations(range(4), k)
    }
    S = tuple(range(4))
    b, h = nodes[S]
    tests = restrictions(S, b, 2, nodes)
    check(
        h == (1, 2, 1)
        and not any(compatible(m, tests, {}, True) for m in powers(4, 2)),
        "Hamilton-path four-chord contradiction",
    )
    # Subdivide both branches of a graphic 2-sum example uniformly, including a parallel pair.
    es = [(0, 1), (0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
    h = forest_h(es)
    q = len(es) - (len(h) - 1)
    subdivided = [e for j, (u, v) in enumerate(es) for e in ((u, 4 + j), (4 + j, v))]
    predicted = [0] * (2 * (len(h) - 1) + q + 1)
    for i, x in enumerate(h):
        for j in range(q + 1):
            predicted[2 * i + j] += x * comb(q, j)
    check(tuple(predicted) == forest_h(subdivided), "uniform series substitution")


def unpack(data):
    return lzma.decompress(base64.b85decode(b"".join(data.split())))


# Mayhew--Royle catalogue (CC BY 4.0), filtered eight/nine-element calculations described in the report.
QUAD_BLOB = b"""
{Wp48S^xk9=GL@E0stWa761SMbT8$j|Ni)qQC$ES3~)wT5eNE`fWz9In??9qun7Y!q1sU4K~yd#rvbbZk;TAwNJ2ZBb2Y?UYEl4{
qu||Q+RkEt2%rmgm^_ioF{(HR$Sd-I6qBZ3-Ml3-2aRxYfzcg~BhL5BP2cQYmu=Znwrw7Bzf2Hx%6+4<y051{)*sXxES54i5MJFa
AQ~g?%Vyx1Fqk-0!q45*0ps#R(#?$cLSa>}6>z(O1E?|VMiled5m?UYUaxQv*E2F&iev=#?p?VQh#^ON1Dd&?IA%daCXZX#wat~+
0<HK`o;_I_)kaM)fiS;M?~+*O2*S9kNCut-V?NUkI4qVB0fuKr>R;{nL-U`dN4I|aL3qglOv&2?8T1nZWqfaM#5usk%G70K3;^7b
M@0V*%c@PgS*qm*X0RHe&I`aeucznk#zDzK*#xu)tfAxuOgE2d#rzP;|88T2KFp-B`cMNGe)ZzfJf)Sd{d+2SM@3@U44NRxNR-1W
NiUB|I`KVS;sMaLd$%38ZUuN+9!#v&ncWwK9s?J?D#VK3U@=LhUGV<CUg$xClY0gsK^|@m=pH`ml%wQNu4xRUlvzIW-*)~=b&W^{
a*s=suA|vB!2wk(mqg^rGYU7Qi#q}7+IgdhA1(o?2%zAJVNLWAH@=Go3sdH}(b?O#9pHou@u~yb!ZrwUMCUZ0&G#m$0^uA^eQq~H
L8kd85=zD89wwu9N!EY2Dq*0-t%$KE$+Qwd1JFBU8TV=eIS)GE<!T1nB8C&X@9aBptvqO2|J&1C=$UlRq+iR4Kkwk@tSp<lpRFq?
SFT0`ek}nBsYS88j^s{Vu@i8YO!uzaHFnJj9xe)Tc&hl-Cx<LMBb#Mk=%M&5j6q!67wXve1(WjcIh?l<JPc=Z4W}Q66w+ydLA%;y
$*;kB<c1(|>4ujG)tpz>ftN>Mux|_Rr*;9&!m%?YDp-nZa#2R$)cWxs{ExV>@O{E_-87rx^zR1IP*&gnlM9fK(o^f-*413lc^s<c
m+GnzRFURe_sNbft|GEv*H~MR&9{RlGdVNAk&gz7Y4-I0%fqzyNi)kaWUk6Tx^Q0iHTftZ$B5&41GbI|>!Q8qYU`?Ddz5DRe2(R|
bd{E}d4wv-&boy2lsH|JRHj8|7f#O^CWg-uLHc(^_H=tZyRK;~!@D$*$Y&Mg3!TP|ZGZc$GsgO`4mRqo0Fk!+Ki~=En)6y^(&r$o
c>4%IzK&btKUktyTHbfaj~N?|xhFm5F3*kMmG~@qubIbVcP32&Ycl$-$*^{BVrgR$|Nq~gzQT?{TW`e5TYohh@uye*NhuJquf$JI
t$D<bkFdCU3i&p4HtTkY-D#lp0_q<+h+uenfq$;TVnbZK*PiokSb8qrVIA;4g4esX$2}|9e9o%i1d{BqQrcwd&b9VX+QvHoxZ`LU
T@#0;{Ma}0WyUif*2>R^#&okM>SkBpU4)tU(Q2`qe+g`_M&rxiafp310lJb+n|#&7A#YYE&A`^?-U*npZ%_f7mY?6bXv41qh5&kI
Q<%?_MQF`H;p+LR%DCiv7dz)Th+!|Y5T-Ca@Sf}v<sCO!zrsb9MbkebDJ2!BDap<%Fb)_5_hmTS>x6_^5NipR{QJ|H&$|6m`j#O=
H6{tEiy!bHxR8eF#a=CTR4`n2RKOeYa(QO>VX0|$ISIP1@VM(nSvJW3f3(qoSZ_K&QUf+(xOw5-Ev}?6VbSrf3-BwZZSD+?&YmK?
Vhq-0#3lUgS?>Op5@5V=_Fi{Vxo8=G-Q++8l>@R@Y%yWvcp7qKzup~DAYu0#VPOZ=J0j&Gx<bn=(n_MeW?kJRa3z$%4Sg1B2d|kP
@1QVJH@X#b@Pv{QZUdiz<_meQ3;UNf&U4sCerdvcj{$4iQ;97N=u$QMy;?a*RfII0@Jv+=MD4qi-Tw-4>M@ZDD6}PSlPV==?MwV!
wMyt8wKtl2$cR~u;QUPVF0_ZepG_F>HPSooSPF_h)!n}c0;3wAm_;i2aMd-aQ~Nl|E<2~>AVhYEIFG}_*?q{R_mTCka{}PaOm)fi
LPM{SUEtq|`D2!TV{tDO1R+C9?3h|GsxLn&i!alPk#-<MCs*=c+2`}AS9@2Re=Fq&b}K1(utroff-Stu7O(AcILWoc?nu}rWor-O
EN5EDI&-(|g66ZJ(%oS2@6x`4vAPvXTlt30=Kao;fWhKdWsM$V8`FZu-d4ra&ckP9GI%Z|QQYg$E19eAhsR>&dvCg60=%XXTbK`W
Sn<JF?S0f6C3%i9$LAA4CmN>#)HX|^n}9i{>D9w;5XA?-YH*-}kH+}%6NuHv0{ddF;gZO$l)_;FV6FAw6v+Fhsox74xV2_I`KTyl
xcWg)W~1ouUaobp{M<?qZZ!mfNBZFx^NYVLI_(4ImKoPLPbTwfYwRL}7^f#$o7spI>6i1>`=kevxK_4(R)c067ma_~MF2<ie@Sl}
*ouKk!~28s$4Am~q2B+$&hp3-Zl7;I#p-6%ac*m6`et}n$7NrVV0*E%QaAv%m7wrsR#u5A%>I$@Ux4Jx=0AEVJY}fPXivUbBUuLv
fN{FbrF5Wh+c>le*S&hFwE=t_qq>z-q66;ekpSmgR_%@b0j6O2nN_n=4YSEc?PLs$4jd2ktH$`v!T{`&;+2o@`W}c&X8}7QQGw!;
L4o2kG=|h3Z%cLmbYY23fAdsKCRMJxa&5Lp7ib~%w#yi!$Ld^u!^{ThvDRp&)N$1;{>$R%lUKc~jtT|B?C(b6!nuYnSMv0xjutK;
aD=A08VXpOTR|ShK3F4K`Lnen%nf?%Wi=CEBv1HF=4T6>C$-b#&E!8_^hYO-^I^NK#6{L0S(dc~DvXkILn{lIVF2q|jz*&B0r5<O
`P%=Pv)g2yuyA3Y+s-}}(9BID#&B?r4b6|sVIHGKN<Ag7#mv3Cy(*GcUHa_6I?KX7^)oah@LfviRBBMEr3t?eDw%_)Jl66ucO7A>
-Gg-O#lc+x?GM(Q*n2j@@GZ-b$oS+#6K$1*eZpp!)o;)`z4*IT$kemY32xp#-%J@VT3qs+nl>ix2O8V5Hz1Y&s@%YY6J0vb0=XjH
T}GE&*N8yYexdu*Xx9*;K0kp?C1&S5_v3QqTxW)QY9TJ?pG1{K8*{LOugcUA2r8pM$6FYgbleKwLpE0;GtCcq$<&lPB(sjPi;42F
9N*^N`&LE#`|Ea?%J>Ak`Jr=>;na}2pI!rLzGYF5L>Jh2VRjhrluoYLX^2btf<Ji5t@nV9GP!`Ls?&Ij^t=ZxXTtyXPCv3fno`*Q
tGb_Pdg;qpOw&fAb{>`Ycc2DO?XB0Re%CkkT&Kl=zqiq|DN{%%#Z^Xja!z-HkK1VP#G*<w%14M1m&5xN{{s~2=UuNy4jYhm+Zdl<
v+IcitlG50v3CNX+25%}vM?z?Jb9FX7%__7&!AzY%3beRwK$n@fUvpys3WUAnHVlran|xHGK+d0tZAV1T#6MQMIVYUvD`t;FK#&&
>>pym4>5WIw<92msP53CxlY6v$Evi#{5kr@>+32~@W~-Dvr>lhhyn2J2%<bmQ0^Sw6jaZ+8G@GwuJfs+w2QFW(g0GcHup1Tk&*Ke
Ap#WtZ;@R-mvS7Z3e^KQ_<C`IlS6}ZdEV*R&|SrF@i12|$&0z4p)8(2^^bU&9(sJ{q2|-DaJ?_+5G8xtQee~^xM;{WCY2UujO$fR
EjTPGZ7zr&+Dp;H(I2HX-}v4SF_&X4=_v+shF%<c27Mp<N0VH@#v_l>KjRs-q_0h{XD|nYZ86KvizOQHnzn=A+<dlv0SQ7c4Cm2)
n)EqGGgz-9wPJRX!)hZkbEwja7FN=+-A<uUVeg}FcxDgjh>+Y~91KA=^rHUoD!x8hsOv`y6DHMB*?OYJ{WUqjfm*6#mfIXo-NW!v
x@a(EN0;;@AY28Id}==OrU`h++uL}e1kW={Zq_8B(2uG=o;0Dr6S%K!?T)*7!raZg#J>sBH<Lvw_yu1S&UGS#K(L7+aN6yBH<|PL
6YJXF_Ll$pAdxSmoTLT5!k=hnX8%8yx!Ng=qS8e`FIV@7IXxxJ`hum-kDgl&<6gnn?_5WkIt@5OtIwYw#<iqQX2+ZtPWmJVm-H~$
OXc+~5APRb{V<FF)_IiwBP^&luHAt3j_ymX4ow~NLu<UJDO|ba**syi`zh8Sro*A`{{UwoFhHjVWI_d_QW9+45-ZVh61IuB%jt9{
_&syK7p5!jk{E3p($Yb{t)O}ZQk9~5a?IHcu3}p{J4(bn)OAF0cK?m7%10eR;On^G-}j&=z^to2oh0F-NTN0wxiHMWAj(zq5!z>+
?Zd8YF#AFv6Il%sss~5;x)TG%&*Bm2z{Nt;l~6JymS>4qsWP_KO+k(3DiPMmlS!;x^tDa3a5eEi^<m&uR%%lIjraL;X=Y{s;=qz8
$s=xmFzaSs0rkW}zscmxgDk&@!o9;+>1^{Oti?}KO!b`pZO>=b0x(3$A#aR0_W0za_9G^jZhB>mTDevd!_qKzC1ALOb49F^g}%{&
8@r5r@vUprc@IRI*6hK_ymj_>#F>`p6#F$88JAM(9z+vM$hTtly4o4!{p~%~Tp@r!9L3nr9>|727Q^UuZc&9{*~U8aw5vwyebhvg
QUZi<BopbUJEexvbnET$3XXv)dgLO_ipQ-yQzDE+2o^b-HG3!r6gXU?ALQjLoOjBX-g7ll`{j9wNK^n2Pf9{LTIJO~S$(rN6xKGw
^f-tzGS+u4^>b$o7^KZ-`r=+KGt2BIW;k-X4qiS+<wb*rIzc7YF3Lv9Lza0r?_@oOKrN!B^qN0wHa#V<t0Wp#N$Ay?n2@Ll*N_@6
6>9t=zI`_We@BEAD8+9)gUl5>d6{6=2;q~7dFKC5^U>rzNq-zY-<Ka4d6Q#fL-DaQBSj%TTaKSMzIc;@tl8RgC$Mr^xORiJWPb&)
5NtfVe!$Hj=bk3Jhq5#+3WRN+Qkxpw-BKgY&_5I&9Mr7o!5vTgA}akZ$@<ephGOA7&+;>ggZZ&JOM44#6F?jQ|GAs^6UOtljyRmK
*|C(0$Md0jfM!n_aocDFB6qcM#T63^p8B?`X)<7|HFF#62%JWAW!WG*e-FFx<EB|J4EH7QQ?G)%1>;~r1<x4Vu(&zr^wT7_>1Vg_
SUsxaaD*6_`tJOr^ID0Ts;#s-&#xIEjUEF0$`;!r<!DU?E=HPF(5{n4f(g5v#F2LgT-!MldJwS2fzAZURPXAfH3pMnzcvE=-*CS&
DkZ{aDb!c@1vVgusK;C@nJLT=E$01MlqEIjCrqk{+qE4EU6iDR#-x`IpWn#4<;(}dUCZO;JPO$HYG}i!e<s-mILyagB<J+CnWa-S
FpdA02W|e?D;XQavYJln`-uusq0u^;-)%YD@EJr()JxJ18GG-n#@qzEH<o{}m{v#iVJWy_tb&d}E99n_%5~d1$%KVWc+q9n9^l+7
-@I#ytFU?>N(376w(qof+T})k%R)gRQ*={af?ocyW3phS>z?KYJxG46?qTnb$gLINKcg(MOci2d+u)H%Uu=E^jMeh}_Ie5G_*=z{
2S5=AgP5_ZHULG(VLB|G^O2jW(<QA=+TJLF)QR<B;oum?@U*h!6rQ&IU#Zjr>~k8Du7be7JFyAJg~^xDNV8myOTX3j&%j;p>Q~Q{
KHUCCrEB5Win?ue<jk0kgg*BeZrX&DlAlEfcI_>?FQ_iPng>!slMbSXf^CtV63kOG1E{oG`&nsCkB@)tc}azocac!CaIgKcf=WYK
cPfsZ{DE!GDrH<gh4?GuxV@vZlCM=zo@WqbIqHq7&$=q7q9GrsZ2hC!PALoxnk3l@Yi}B~{vSZITVc3VC0RrJj?8Gg+ONRXQ^D4(
B)zt2=@pOYD?3<h3R18cp>GTlR~BzoSCRJH=DmBqICW4pEIzDbV@%IwofEynxOr1C`VbEdDWEc_Q?4ftoN!K6?oI%Yfbq4Qwow(K
Mp7#G2Q<xyj<ph^)_bd2#0TLn(*qRmVl8blaS*6y`D?5xuE4c6yr@A240Q`~M^lX4Yh$!YQ73&>#^r#jj9+Q$R0B!q8Lvqpvhd}&
U6&x9bM=HW+@Ml0RN)%Nj3oRD!Soq1G&8oSE_<7A%T-suOt=WX(aJEg%th8e2pL*eW+Dz;FN>mVQm5ix<k02mVzZJi9Noa5?Uxw}
A`61YCmU9~E_p*&2T=1Osa%9vp49(jOtWOtCE{{z*H?D@j!*3c&K0!lz9uqgfKhd60o?5C=6TmQXeI&7RNwup;7UXuzt5-i=kj)G
Cmb&4U4pQD(txLShz+>YUgdL;SR`nrJv%*oPD4M+W0(L{cU@&T1Cl;3%Seuke0};}HMXXu>kSU{qUb=ZL6;T=;E!_J=z;RKQu}ED
>8;i4yus2or$Q-3%%VAR%*vG94AIQ;tEg|3NaGWNFAyZ;0t3oVQUooS6$%ON#;bURgn(lWZw%iBF<(H50**AlbgX1<QACkHWpOi`
lV(H;Bdbez0AJ?w%!FxbgEwDk&JDmOl)@EUW_FLbCtemIygjQT&tMyK$P@zG8hsW&Z9wxcEMsc69Bbb-tjf#6#qDmSRv_S`L<S4R
2X_mJ&gbu<bdNq3XF+jI++t@)ubN@c`|{-B_9%;iULawV>U39(=OXDy85FT{?UoTA=4*t8>^SK%?0$}YAQO(A%^9!G_qDUvx>@HH
F#blA!%glk!m?PILCP{7AOxNDez5Ie3og*04^sPH2Ob1*n$C2dDkyCs5RW70>V!K3j|LrhxCHQr0?gdaaxkfq>F^|xg78DZnTl&V
6VpK?Vri5o*eQU-c-QUpe6pRpz+D^a>Au=n!I^vhX?XnjqIUczoR{0Y)Qxpww7cjQu+t!?6VKBMFCf-!fy=I~J=11~@r#jSB3%4h
r2(ke2F^6WBe9oM*Lx7-;IVG*md<b{rBsT`E<awb`&>LfNw>`yszBj;9jJLbd<K@c=0!$MP#N50(zHi8?Tp6orHwA>d`JR1`{w4~
;yHoVI~LUs4E0=D{Kob$Eu>%gA4vQH0<S{Nk)%cRYKOQcMz|R<rdj!~xTPps(5(k@Sar$&{7$h=4O5y^(i^a*DP&xRo_3!dKF4iF
e1NfnjE7UJinOSkF@V$ZquicS*a}S#mqYWngLE?LLBo6yVpZ3WM5p7ZC5z21j}!VcjBy$_SQ550Q~+0i$U+7MfSv#xGwv;nIM|cu
=prHiH&-?Wu(r+SmH)fP2VC(eN^FCBZ?d*@6uY_<ySnYI@9v`e-<2c5f+SrLa|ISP21>~_QwMp!V4Oy`WnMzdcj^4j&yxqi$SD3r
2pHJqDFnare|?wgT8>d_xA-!;jITe#P;rQ+%XGjUBF2OIO^6ws%SJ^e@78(Mb|TIUX2}x`CecCwHZxGA)2~GHRgRg-V;{;s*a#T0
?~YT)XkQrrBCwQbT{FL+z|~M3zLAq#-p{iE<R+kCr@sVuRcSc&wUp^)6EbWixc@lC7GGcVd!WShC25PHI|tu|jfk?JxNeaZK+iGX
RVrh0z}RF{>T|Gzxv}ly6<L*<ywo5|WgzbxBS{_Ur*Kk!*6FWri=F&A?%J0<a$CDpY9XZ_1o7$9ro|!a$na3IM;G)>--Q#+bNPU=
*#Yg*)KV&T-n%%M_l18V7P*Afp;1>(!EbQ910)R&fVHLfkekF21>j}<CYpfE3Q&Hs08_*S|C;obSHf67fDKeAWTQwov7jZgtIE0+
!*DLZ@M7Ebgrvbs!%HQ1gW5K!t-L3Ya=jplSuhm*4Z|Afzg8Ow!&C;AH&Kq0&ouF`Ae6~%V8nty`!4N1;ErBluGDJuqU_7)uvA+P
z=Yt+HjBEtZ=S^wxl?WU>z5~Geea>qWW@dQ<EN<6SF@>H$Ld~RL#=w^NagStX5$ccW8j!DMDL!EAmNJ{!O(Js<CsTHbl%T6qYntJ
u4BXC=9Dy5=Mn}xh1_(`M`{Gtx9v$_8sMDKR+pqGXxI4OC~t;4OZ0w5JKfo_+!kg)`lMW7_j(gewKKQR?xHQhf&!ltgtJ;iC#SOb
LHtCrMk|Pw1tiH&v06ry4{m*9pzp17Mb#`{tC|c!5UP?LIF_la@ROk}51l7ar4)4^ad^$hec^4J;#Zb`8j8Y<=S(!%kMm<fCaQ>o
ZqlL|(A#=W-^PyQ$RTyJ7CX~rt#N_{ZpR^>v(enz3DeTF>Xr!4VKKV*!N7a`tRh1LlL(*Ran#a$+}q%Ws|=5jCzM$?vT}qHBk}Xz
cGZ%RL?kO0l-R3qKE^|CVZGcR!?c66^5f5Q%yO?-D%6o)2~q16U<3Md>Gkk{C+ej<NxNKhG9@d;H)2DHxhWC_Qh!r;&kTw}47p*7
7mBgpJu)JguE@Duyb|N?h6@-CH6F|54#$k88i3Vp(Q70`2X-^rj{e=yL|qF4#3nU?7efQ)EdmxR(gXb$EW&C#{s~!X{NKsma(m-z
<1$T3G=;(ih-2BaQmQIFmU=$28Ple~6mS+t_EJu&<dm6}hJsYUb8HF$dP1}gOBy7*SBi{r89k43#El)_p|x?>D~1d{Y~M7*7gjrP
)v1kqIn_X**FRdZx+q@Qgm_zHfJBXwd?$cVAc`82qX$jNG9D!xF%XMTY1Qcj9J=5<L(<#)Ep}v)_%}o>5=^|UDEAsr#~?<jc;idr
v~1f7ftVQeYmD+Cw&R@rS__d>y{cyd8C9%>Y9jt@wU(j1iALEMTBI!ao>9&aZ4J~uT^T#+46Oa1xy$mrnMwYrTmpzd1FW1>JdZrN
2sA>{QByti_Nte|?tC7vf>nAz{KA`_bmCV_V>WC}=@lS(F4#nkY0CD6Fc@?<v2Y(FY;Ap(R-mL*jDImH`@j<nS^W*o6EX8_{$Hp6
B+U0aQ<EdjKjo*g1!}Be_Wq3`YJVx8mjv5E$I41XG|znVXM=3%%Frs|b|Lkm3>_E?gAsamsA+}h04N%1yRFKr4-yl0kMFy4Qz*MP
%u+Kjx?*dCSfdowXmo^%xup)=POX&byfsG#VIMHhdTk^4D}!Fv@MIy}?8l*~Ds#-TyPRXM<4#+wM|^#x($~vIM=osgDr0zlhu~`f
%1aR42Pw~<Ba2A;kjpo$`p{@O*k+rwRn*rgE6wq(;dk{*W5fxZ9?TO?yFhS*gZV<8@RIDGACuBHGECpNtm!9aROIMh9G;D<hMl1;
Sl`eI4Mb#J)|gpla>JQ%AEUwpb^sUhLx+TeW~}tm8#X^Nzy>kU40-7=y9kW7#5=A_py4zxc6KFlf=LkscLCWp#xRTqsGOvb>ty!j
!${<#_%;{Kq%raaEJHUtWDvoNE2^Hb{ZIF<GuiNT&p;f~*jmLVPo-$ze=ezaHZlgJJJ&=)ssm_s#S&%I4E$jK4B{#1wTR(Z<;ZRy
Fv4gD0H#X2icH-G*BMMVjlyMhhJHMsXd(6L5M#0OOrD};_!=c9UuW%1gKlCd{*7}9vn8e2Q(wYq^NSv<%Yk~L%UJUC`p71jgU*aG
^@&p}G+;l(ROGsK57mj|vDUcrQnx1IqIwTk4s_(`3?rnSVA<%hSKVw)i80&lFV36(2^U!C711zUcve)fk!J3?CCA<5NCVzoQs==e
Eq(5O7wNngTNckuS?6rDEr>n2c!>Z}(-=efT$Ag-Z#E-1l>Ev)f(V-<nS&IamI--)=xi!58y`choQYuK>XN*f+(<ZHthdWPe>Pf3
uG`l;N-ZH`$Q`azf&l*qwMePD0)DALM7|}>l&2=fgRTk^6a^_wybsMYQ2ww}wwB52l@aZ?7Z$w~HLsPP5R`E$sMK7m{0($PnXz>O
tjTK%?%Rk;h<H&OK1L&E8ER(jrKAPURg4B)gijrsiAm{Pg(X4+N|xRxTxW%hhdN>$=`*J$9Dr3+i+Gx*unS~34K&=TOYNSbgm~Nb
1Bk$=mb`srt>&q0mz}-tss#J&SJUt!`4oN=LOID(xW!(N4f!|I`)!U?7dzwIGSXrt*dBW!@lcYg(wOLwchq6U7ZUk!k(5F5mD0Wd
m`@u(6w0Rp#{wn9w)3UY@iJ81JW2RLQMVV-<1x)p9REE*KErAe@X*<!Vy+k^x(hMZQ&oTGrn~c3Ler;?m+@gL`c}HYY2@x6^qOSl
%k7kh05zwHeLzuLS8RP^*upEpE<1P5y%wXzvBp~xSX&s}%X6}^d7%B~rbG~Ng0_K=n2ht{*6{cmc$yU5Y067c&zwK0UvGonRVj5z
Ll$TJddS~2cn$W*ccn&}`2+UX)BxEh?9=6Y^{^YM&O;NQI;?Z?5M&CRy{!%^t$|ssl-IvX=_rUC@KzIO>#ltBRXoYHuFX~aiF<Fs
uf)XH89^Yp*8tarm14aWS~TgI7>B(M{{5S=@|Ek+VS+t<b;Sp)t1q3D^o0)9@YHi$4Dn9Q@hjjR1I(oNI1w{X7uF4Ev$2}e9TD59
<iFW7Ck)krx9Ci^J`js~z@YkE7keySZZktml7bI8c`HhU@}%GHCG$|7nL=+NkO*SN#&kn<q9JwF8cE!<udZBC+0gSGtg!%L33<My
uObPK<pgZGK_rS{m}cngl83#s=k*F4VHf6~8wiHw0zXZrVGH9Ngkij*l&Y$9WC@`mIqq}7^c-^j28*x32nyTNn6TslXGi=7V`%zh
`{P}mXOnFK6Ux)D3CtJy>zfEC#Qbj@1EN*V%zfa3@66sRa{6W(c?GE<qn{hfeHB*%s$ph9SlM_<p7{N~@|XgH2_lzg#mcM_?Vcsz
0tgOogwEr_Y_I@MTblZWNT)ADU#|)=%I;)!{7*FvrAs0)<23fKQy<G6^wz@AZx{|T^MeS~FU5}j&%W?%fnihljnX)bxUh{@J`Bz<
QBKo91hif3y_0^I_lc!ay(hJ5_|k+c5`p3*=-^AyLDFT9fiEzW6JZ)|Vqn2$NHTv%H(L~_pN3h(VwX&Y_dB=i>sV83ORY)9-wYlq
5*X032{XE^kp{AKp07y>yM{P0B5j>L9!XtDQzjwwvd$&x6PM`Xk;rPZ+Trcgft>I~D#J?J5cS3UHR<HqYzboaIYaNr7Z>7w8NQe6
-pwwEzTBS_hU}N9c1l3N-qpm)Sf|^Lg$05NT<bb5?4(EKeQg^)Ew!F_$=p<`;N4~^{)qjzd6MMSE=N(pnT}~>wMl3zwB0rFI;zK?
@obQ1GlluYF6Iu_mg;_es)<$AM`%H7%@q|mqMCQ&z{R%`HaCK$>MOffwxR0m6mGWGo11=pEz)+AGo)C#aaPdHvugLm2=S=nalP7e
9Qrgj^fO{su-UUqWw48tPR_2<84RWjmTkGcXq}anrUw9+JJ{k2iPb&0$nRn97QP_P2#ux3Ra=1N>@%0m&zrflEJi7Edt_()3QXGp
VI?Zv4ss`LLb)pDAwW2RF2Fy{vJ-!2Q1fK%eXT6GBIN^id(ZAX$GcfRerB1gv-50=RYkPhw7NVp(M8{_HnK@|%T<rP4m%6DvC3GG
t=CtJK+{j}Cs|8`yloWL1ZOY!`A0kG6L`i<J;BW_d)NE2JcF2z9lj*PX_Ca#!tJ!QAGd*`DIbSmvHQF?!%2vAE>KVw{}{gi2_uck
pYV1cUh^>zGcC0FJW7W<oLotZz%D7@oZR7TLfu$&(A>2bdi|7o|FTy0pMMxXqMiFUy+maFjt|WFEAYrJ0vTeX|IlnbtLq5jOzK@!
u(SrJOdc_|IsG;kNI3PF@e_M(umQmB%pr+>RBQYK%+7+G*g?pI$9k|gdTAPD(<QW9)%jk=p@r{>2He*m=w2S6!wz_gg9rY8HY%|M
BpmsL(*E=b{}*!tRruFn-5)l+C9vKa(ZM9c`VHH@Vc`VHrYnL<-$z9!dJ?&!X@M6dZ^*gcRxI>YOV6R~k#q<3=%y;ODq4?5#a*M;
t5JliwrV2f@Yn$5vBTM0d0R<{#z;GPrkF7cF%H;{dXM-?#yvo+S<3|<<{z0}*#@L{-$bok=1U~#5Es^5M49IG=%YAdkKI*9q!s$I
ls$rWCp3?aSPsn$#_+iRv~q+CJRPt1w1w@B*IFn0iXejR#B6HcQIBHaUx^6@TW>xFbsY;98>WM<7-86Zg+|+%{??(wQD&Ntwl8Ym
*b?;h8l~(hN9mqiYHh~+0l-RuH<9-#RH$LEQ51i!01D8$?PyXw=Tq%cz?zLJC$r69!Y^pLWCDZ><D5)oRvjV31;6`>?=t`NteEy?
|2?qw`%4@+n#Wc6(i{pHW!yc^^aUxhmghxe>P+x><p<f#%(8ZRdOAu3lmOm=MdQ&X(*96d9eIjb^zc41AaIqH0j;GOK(hMsJ}#C=
#}fNuRm1Sw=22jEts#l39BH>%Z^M}{UrM{2lCPW$fxg>>rB)@$AOlj4Z<<}l?L-D(eyCwYdeb9!PGb-6M8`y218kOV=HWbFiu_%H
ijcb1l3v!LHo+1eQ>&NK(@6n=KtD^h?JwnOa@lH;^qH<xLqwt-%Cg-Caub|Na;&KVsbxM7^(kaTT~p6h$mvTL3H;?{m^kq2U6Ns4
I20S=#L_UqQ$tC-k&37g4V5=N>~#f7!1u{HlDynZqgFJ~FMAA1!E{sjnok;bn(R9bV-@;-06ZQx>;o^aPuU2>eaKVr?KL)@ELcw9
t<#6*;3eF3u5+7kSG7%LN^KEgeb~4+MT4rA(saaoYugfVG!hGOyipu1&O-1<3Nl&jcxp@#^UNh&V-YCV!Y~>_cUh)EJCUgO9y<(U
kr|dQ$+W4nF{W`Vpd+GD-cJ{hig~KknPb+($Tnh51Csefo5<6<w7VaWU$~%Y!jEp#)ik_05?omS6}JUWAlU?S*7BnF#&0j}M?f%9
-@5d@rtiLLFjv2<BYYz0(^~P^vi(pol;{ktCkWS(=&9?HM!Y)6VJERl<Hu1+hcDS7y5Usd{pzXSn=2`f0^Ux@eL;p<PRLT#4Q=Fc
Ya9+&7yDSR`3tsH$T*<JfcaphJ{cEp424SSRL>#ShP&!4*}blA*y8o_JhRXQNDocK9DK(?(lS3fDI{g^B{gtq)IDUZ>SQH=ua6!&
;Wzn4D*FRga4g`@ymgVB)L|HwL1;?0Vwas`+BLKg*?z%&`vrs8Td9#5GFkD*4aQ_Qr!Rjjszh%u-2cO6h;34WPQvtc&2GtguO&xa
{@vP}Mpt;NorQLi&E)in=V$o?1Y3}$SX(u*!w1&o$P#!*Y+?=y6@l){e}aTIa|Vs}wTMKroUyQtMp=YBzk$ZAAh*XO-iMyqoS+~L
X;WETB*%1^UA(x7-O?OqofY!U;LXF<C+({(w}WR@eS%r|RCAqynrUZag$Bz)B_jv&kQo^pcU3XFrHY;_m{$e@`c`s=G%aET@Kk=V
c5wbpj+;9Uy05q8mMxhM<v2yxHY+yfA99nJliL13*JFnY{)h_IRij@o-N}*6*0`To`H$%HEb|OOVR%eVvhMm$aZfl*&m%ciqZ2Ts
Mi9qFF{Pa+dkMQrs&wJ=dhv*G#8w4%vfmjki%QllE+O!QI-diL0Sax&9O?S(LpopY)X9}g)p2}$Ul|NODP^rOPJY`s{WI?C&;ttO
f?hII1E&VH2x2*BJQ`d>Yqm$XQ!XzX@h9&KxKDMoP)&!u4sZKnr^Q$O^4#T(eXZpbMw>6@Pw6Dwy?|3?^a>e-?Yj(98TQ#vV=`-h
>+pO)3hSd*LAY*)bL&lN&4{1>^&isOQX+A|6z55myRZIpA+#E(u9=?`U0Mg9CotbJT1+&@P*3P>-P)QDgk(095+^Te>;%DDo*51H
qN3NYiC!tyMv^I7bIBq&=u2kiB-m44=fs;FuJhF}Ad)olHvRQ8;c)t$E2v$GxX&gKUJu?3qew6F%@)5Mr0SGlol%Tvbbwl8yg%qw
M0eGKA<KOAM(Mro$S@1(9(Sm+=h+{MVvC;MYJ>XD0xgc9NkT7H&!_QDSVd}h!@rj+G_wF?vae3!b8v1Y$Q~}I5?@m>n0xSR{<;U8
c(@~iwg)@`ziRn{^DA(j9Ty3#_~Q@m%$NfvH_*dv=um9cm3=|7Z9B=4{$guusTk*ku?YbF2_V{D4MNx>(;Z!nOjK!|+fzdjJZc}d
q@A<$Y<8AuS8pAta8N;LSXRCvh`R={;yZ$~DJ)AYZa7HpK}pzPvatp7gB7}obI-TMk~^ZIMeE%ct>X4~wZvgXQkFeKy6%Cw74V2(
FZ@<B=AO{a^w5RFo+mC&IuY$b=bodc1NvFX(2~4mK00r4ZOQ!C3!XbwPd++iM}Dn>ysb#oqHs5Mg-1h9Ox5+GkryP<Pgp}Bq<u2c
?jA(y<r)ERa|y<b##IjC4H07p^~~3$lCnwIb+Y(h+UW&<F9u_q06#X7h_xH9>&L9vGo0|Mb%)TJ+&HJ2hf^t};cIK#P^Fr)#S9xe
7e?cOW3=qU(H;o)hHJ^;kv}^R*5lF8Y#?;ok%MzBqX{ar`cu&S5rb*ULFRW-T-h4IaM*ZPsMn=#9x2g}gBg;NR5_?u2$=1)*t^8B
-@^fXbVK9ouEqy3WNEL<<>2rM>T!Qu7MT5-8NxwK@Qe-m-t%m%GyJI&ton|X$uyDA;MgGM(|m;@<C_IeQpeOD5TkvB+`**k77DP+
wK{vRU_ycSyx!!{9+&XG*|VNh1)k!%97&uCp}~siA4tv4!!2sCn9)H)KpMSpOqFfuQgT;MvfwhoK@UUHouOI;HK<yfG=0;lSn98>
IJvio!}Ojrkt?^oo`E~WAp3R(PYsrCd0tMi<<5f^5&I~}iC{=~xj!R$M~Y=ZQ=&q7w;^$2KPh>Af#)c<1>H@z{0__cn@2a;m`J8S
`<E_q#s3gauhgEi?`WOfF(Tk@4LH+4ohGcJgooEil*BqY;U!H4O>~so?MtXmPsok+@S`1RgH;%(60}BCw}2dLxv?q*u#oYx3KjCg
3#B~EC>0g%salI0RP1T4-8UCmCFghvCx+A6m@FtZ7aH~c5+||>-e`qhnaCVBhosxzolv<4=_e6U;gEuyq{QG<oAUG=Qz#e#{O*JS
uU|yq%$_}<mQi&W?9m)iM^@;P5Q(F?n)l|^@w~Vjc|6zkz`KUF8cxat#D(9FbmXOjVKc3+D7U90z}1Q>BR1(0`E{YoA6@{bJ#53@
IGr}rlKqSd;3J-BnYYE24u>5N*vArATa(s?D@?{8i^#*vLmd0M%gcd2BQh~318YI*Z;xY>F~jeQ6c$+l6qiA#7K$I=pjG#MBzKE6
svD}Y&rlU~<x!kFXchRIMV}u2YVa;ZfLy@Z=|pO#U1WxWlY4x7(?m{j(Knsif*bMyDXfEA2gyO#eq5=72^m1wDC?2e+aX3sNA2EJ
T`wkc%$us*nPTj-f<dTWp)9RE76ed!Nej7bCF+`ZB)We6U<^Mcgl0VY3C#)PXy<orEuW{M?xouB4s}A1$YOj^;yaRJ2hw!AJ+rx6
<mvkQ)UTb$g};I0Dr3>^@9~t&$3#kC6(P>5W&MY)$)+y=c^>6I6Sydr(?c#g)Zb9b0%~KqJ}Q0CaweNliz0<9QiS@rBgfbGV+uhm
H{{xA*iv(OVjs37U)!@6di0fJs*%i7i`~_FnP%PojzWuss{Q~pKJn^Gs;n6LTb?pQI<D_H1Nj}x&N$(Kl@7}S{G3Q>V4K4M2*~8Q
G+Snw!_W~u+gHR~gP}SiHQtG4dH|75P&n$LDcB5baKo_GgMRhC4vgArW1oqGIq-sxGMl*3h4kMDnoUtGJe1gxsG|J~jlrGhTXLzL
;(_;RC_4<5fA`b@!nP3)h#g_c%&?g-jO7A$k%TK&=kfA4#T@($fY$woURA!deTHTYsJ_vnR-*jYm1@9~VE2UAG~@l=2pY3VPOMBY
SVU=NicVid>_BTlSxT^N6U5?lOMsZiIJ`kTO!q4LB7!zbBF71%g2FO>3L{NmC(?UCzcAJ0K1%@o_a@VPyE$!*PqyRXjwK`Hn<%q*
OQBb_DrI5N^B#GV__X|B5n<J@@es;IdkN*(dVtdyLSg=i!0H6mdSoN=TvdWp2LbC2kn`><nD>y0aR*s8<4_TLb8ZAaoFxo|+GIGm
D#6no$ODaXJ4H>U99sdmlj?Z$1N(9!Fvz7~sh<Qg0GLAGrqoExN^H8=bwl~8<EU-n;34)3q-Z`)>o6gvU{bY<AN`h?=MERcC#p`(
HLQQDtUU)oqtobv+xcbx>LkRbWbF-)##<kZ;tFzczOlJsL@u2G%611ed^)sY%z#vX)76e^tC_C2Pp0|Et9b&6wcN7(pH;Uk8a0<n
GfRQ0{Mi=p-<%ek03I{XXc=QUi1tqMkop<vK&m~a)JRZHrKLm0c3qn5I<}R8E^wQOFo53~m>jaPg;q{`k-3R7#8}nb0MgZX0Gg&m
E=~x^tC>TyZ_Gn^(D|9y3?%MkxKX|QVX*qUo8Ngj8H3?DC)QK`KOQ)e0>IuVf_*<%ziH!(Rx6`%9Nj+8_Y8x9;X<u_tHD~rwD8c5
z(6-d>GPtZ?sj798KH&8X>`Yw`TgO)WqPOLFko-7xT`t6H!vl*XT#%-NXGeyra4~&E_=8gQ?tbv->ayPb47R-8#PUz=Q8x?q>SoC
=E;l9f`701Q#%XS2}KyFdhjU||3Bj}c0RaDD`>t;U<F>ClLoa;PAjOz<!8Tm#o5WLPLpqs9V`ca5>_fl@3f}Vr&No2F~E55(THZO
tL-1W6o!#--tQ%@+#Hyu_H-iFg$wDQH{7ys{p-t?{*9^C#;#H5e$<EkRU+}1`gss}pj}AQ2=Q0g<bOpq5LDV?I|wNCoS%sY3@Gvg
Cx^^`j+vvXQyl_Y*j0<G0nA>bh+p%Z)^>s{ctf~)svJ~$c#qGjcZ7_wGCy!y+JD+!(qjw199AsIt)4{b=(15?^udskL4Ao!C)kAw
Z}41<@DMfjPz~5>Kzc5Re!Wg(wI7Q9sgkP}IYE6>Y%AvaZ*e{#;PZA;3B*8lp`dS=q+JF*1Cj72;^wmvvE;%4oIIQ)oePT`GkO&G
#{yqpfk$lb9fnSa8^0w$bL*kp@GG)?hoEVg-OJ0UU(OsxRmr`Ky&v=Bthf87N#48p*@U#UZ=jlrb_{mn@gyh;v~2g(V-}$8DiqWV
fDs%_!U<%bD#mD1HS-pVMwQqC{YZ6Dx#uq}JNU<-gVnq<x7&+W%linO&qL9fd)Eh9Z<7oGfu-3&*oT>9vSpNWyooA*g5r{Bj+#=*
jMYe$+2bgSZ(a0|eI+<f>>pQc1dnp$W7-~_ubXMI3ZH5<0b{`nZ4cdx<6%KE7`=E*o#DLCOQ6vC2DR8JpPr=mM{2{Yyk&=P2ciwU
9~|ps4-)Zjwh=(Wx5*-cYEs}?O4V*Ev5K@5)bR!Kt0arRtQ4kOBZpr3!f-HfQ@;4>yDT&*tj!#M!rs0rwY8&+G=-EGDL|04mG*%z
^WLonhbAPRH4+wizdnPWERbf@C_!CKWDRM|W^deKYrAWTA1+QUmfR-b!_@b%)Qa$8$-Zt4o!Y`D2ka)s<?#)cB1NR(A(;X;Hy_VS
|69y6m3)5QvdE<dX_7-3WRjPa7FYypLXwqnQEjG)81G_`fSkMW6lU$UvNGaR>$pt*6?u~`j_&=XgIlYhgN^i_oYpR}Cd+!>;)MW$
ZJ&eAFKTsoD{9%c59Lkn20G&M+8CZUi<=)yRP$*u+bejBVkjS-+2{*Vm^TXrkZm`&Ip(@Jn`3X~Y9<2h4KkGNSxyRoT@fePAGOj4
mRfQJuLDVKBkewhKqF2R9QneBZQf<H5&=FT<6d&B{dN_-V**oB30G8mRLOnK@1KqY`AEKRb6z-Ou^asi<e|0ren{_dYA!eOwbHw%
NY!-$#A|KOUjDU1=zpC%-FotJd2HpYpR7SU;C#S=B>$u#%t@10{Sj|vtoK?C`cC3OpClnUM((Rk+x>E^+#njR{;~ZvG?V((6Ox{c
ISnI)GQ1F>0n!`VQyM8cST_+vZmUu#tpSz(`^xjTP8UO<TzXo;@+M09mIQT|3{lMO+8)uHLR*=_Rl1eIq2f;xJk*8&D=p&}SVg+(
*db+_`*pLg_6$2vM(>sHlnHZN9s9>Z!U05aeK6Tl3QlG&nmQ80DGrPB-JL4pUsGt;Qw9v9)=I2yYs5;rX3aG8zbve-R#;KP#RYt8
?;TB6@G-(oUaYDxDpCCLy1iJy5j^$W7273SzZsM~GQXe%7mz6z7}*jn$ak<y_o?%;fTZWHwnJYR7@fET!6g8$SKa9U{;si2#%%FT
)qSHo=!(XWX<xMyq-^u1pd8|!eA|rbt4v)zc)SXOj3Mm8AAYOPB<FED>0D<|gyJgG&79s?tciB$yVjNxiN3{B(UJoA9rb5j2K0Gn
^~rPrg~_zSXnK(v8M1lrWZ<pEILOmnbnMju>miU09tPdtC9G^$v=;Y+j87Dl@0?-qh3ztai&Mf;Rs`<DM-0}=-wPvk!kONU=Xk~@
Pop!2w?L?~MNn-&x|H*ajxUE#KuGzyqq}Le4Lq}1(AOj=2;tZZDc9pD{2?cAV#l=W=QH_HVryb^_j!gui9LZ{pPtHnxE9CR>zwzu
Vh-A2!fa~Hz$p~KU`SI!%~(aLcA(Q{A0X7<(Rdms0Rq57UM)|@-MyG{VC6o}y=rn*B==#p|C`Sgk!=kMz#9E2xS<oGrVSFV?cw+Q
fcx!x+d+pS@ep&d4_WtdRUj!tR7y2scI#gJ{mQo+&QBOBK6d&pPYN@}yFJ#|56ZvC{EK{qK{a@OzL`uHFiLj()$IB(%?{BH3hiG`
g2tPyO-GFKjGI9k<LxA3C=J%R7g*N|>c_W|V6*j*PZ&CW1_HNE+`{|KxAK?}FAnhzk1XqOqxd%dB({RTnyJ2$$mbE((k35TPa>f7
{sjiNDCPjE@9{5?OclB1MKX3NHPwZ@vbKzJk`@rLHrPAYXNcgkbAHb^v1JsNU#v6})9v|Ev3h~S&f_+k8@NGbm}cf;*qV+ltp|F?
x523QA~h54YyxuN3=eX^WF?L5v2n4-IIfb=X~ide^fL%?ogyklvY36lP?T|_<r)lF{VuA`8(_7Z65JfqLJLfSVaa{VYNZ@r{H`O^
OxOxm9Vu_Tg*ekCzsd3O)JPa!J(ACF{R>i9r};=n*X%z|SG4aOcSdH$gaK{GhRA>j)hW3kwVY}^R1HJGV%2FyUY&;Kr&G@3+;Un*
Sk22<V&y%mx*F?6Md3ztkTJ`&(6nH*eOzlidg0tGokXPo(PIcKir<hi?-su#moEXDv+XuW^O5DnoOoN#4rbi{rQ17=fp}Q{;p&kP
Zy>XMAcGTsTNF+v5i`Oh=Lb+foXjZ@^qX)V#gA{})sm~TW^M8~z6vbE*!P6)Ai$uiBZw6}Ztd&AJ;9usTQjZ4d{WzpSa-<(@EaPz
4S^GJwR0*EM32G1Y%mTH2&8iMs|~2XYOeBJ?Y}%$ZKx*e>I?DV7V~jLFO8UOYK_k*pZjh}t}l*2T;8Gr?(Xx03m1?kIZb^rPh9_o
tQ)N3r##J?PS>sFr~<t^hVOuH>C3+?-EmfWooJg)MOygR5kPlD6uchjK^s5$$D-BS`8`t`i?9zfO8+;ovL&2c86{5*99j3lhzPh;
NCokveI?U5wKZa;xSiLY69->(;@!N<QUqQ%aw4<Sg;8s(ZSRkYNJ^7TXfI7h{h%eUY-Rw`X~8Gd)Oc4P4lrn%`-ME{D0(Q*fQr@c
<ZaBSO0H`IBwczh(iDPgkfpY?fTP2LV<up|i%!UAt_MQ$$$3?jN^K6<59x-k05)X{QvE<SD61G3ToKo#S&<x2e4Y<bq&ht{(&~_k
NID{sNbv$PsZrK_3{?t5eZ}S2N8GS6l8;*v{KUX<K>j{<@>oUmSU+)_El$cx9AY!**OY9tAx)b!%I&A<=D=x5SG@s6-St_2N&GDN
lLqAdE#1xiXuzoqWx#?as5K(4PGmhtPsx;wt;eGC6Jti;B*^r4xOk5-%MP4iXRwe2+rm@|?2%8OSnQaAVLys8#&Ip7*Uq8oIwKqA
jyayt<|uN;B9r~g!t#IVBxFGhftoX8DvTp%)vK+AJiJ0<NWW-Qc{)O@5CQ}o<FG!hIw;HeOkmFTs@h4exv&C4XVQEsIG~tWoXofW
eb{Oo+P{LbMjU005&TBdX(lhIujIeu=&4zc9ETtttQA~KhFJIR`y-s#OiHp;AIkFdt0;H1<kChRaE9X@EK};pUF^W|0LQJ&&ASXz
I$ST~U>mraA$VO%RD)(ep7+3Y61-*xghakyVC0HJJ*3IJ`_c25F~iQeCQqYAJ4K@)C*~Z8sG{r`l}86F0g;z*>AG)=j4;$?I%8OI
<*!*`nAS-z^pjT@yDM!o8A{;-hp%CwGg1laL+^jP+8~FA@_bPG&%)Yzs0@~r?T`)YbsNwF%#PDYNFa^SX4N6tOkdOTBbG9DJAFzp
&r@<)1zY<v(Xe}UeVD{uV*6@uTsiyqmk~p-5WVnBx_#zUFY>MH@N20ZIhPW6byEu*4rr+O*K&op;Ybcf7T<EG_gP8IWD;lbJd=aM
O~3U-mkV=tSq(AZrCWs3UBG1*)Fo?HFkwX?cWoEmo|bcV302H;hX=sh%`S?g1OkdV(oC-P1g;tmG_F=zFR=GwkHfgi6r0ZyJq1Mh
tZh(AjI3l%&Xmrar*HekFBJ9DQssYmguNN|(y*wuu9V;V8@EZcJ0)b;K&u>fQrbgxohI#lbskY(kBvm)8ig$^sB4n4+%n16>*w+^
eb7L8Vgv8bdk-{uxO<YSD~4Qu(B1Xk#4FwR7ikzEOu!oYx))S(T%<8c0zY-`U*mGIUM?0ll(H{Fv3|m5)c5(MHrDwkNZHl50wBZz
l5)MVsQSjE&cDMW@Cd@F8h%0P`FCQ1O8C_rUJkW@Z6e%_Uv<>Kk)y%myu4fuhlyb4o8$p!QF~K{%ZSIj6J<`}-x0NaF}*(FA!jv6
&LICvLh+V|Msk}8^*aUsVn!X6r4&3Nu<*%Yktk1Y_`c)C8W)H?Vhd#8qQqJw;{ln~_S*lAcUAMCZc3kzVbIzc)E3uXze;wP$F7DG
D3VwMgj4;7A*@^uWKuQKMGCocE6S!SxsO&aD39!qBVs~W2(`@O`AvV*eln^l+sQa@^vytwFdJ(Gvf*%tJU@u^bg6-FOR@hdOh=9G
(}<3Ejd#h7N@g2Cu^1&nk({zA%e89J43#zFRJvCV@&CYcjFSo30Qi&f<m~O{KPHR;<LwBKds4|}FNY}{t;Q$z1`%W)Bf-i|n1EXb
Bj&i>us7DBD`vg^nydtCvrv5;p#i0cs7K6tk#9NNdO~=X&Zk$+5@b;cF30PBR__^kjp4<D-2^Ujlwv<r+F46DBEuB;3|wA^)}mZv
H-r50ugHdd5GmnSzv^gK(CG>_u8~nsuy$gS-%%W^Cj>fEKqw2SOJqjMOnIsKQ6tE!uAg?4s0uEI@><J95ybK$4G@SMZD-80b+XJa
=OT1_$X}GB(th7zpSlA<G_$EA>U8C^l2R1v%cjcoZ{Cl%H&T5IibRe_!P}Cu;e<w#M(>HuVu>Y=rGsF#lfIM)U=5U63R56;@WEc_
Kqn8hkwSvdEKs$qznFi+TR5^F-f|=m3o>=?M5C$Eg=YO-Mc~1TA(4E*!|Up^xKJ<gOSbW*1XY?~$>?-caU<EaaTa8a)v)Cx>V}U{
R6s?DvO6N+Uq~j*x?5e)c;#f*{7V|e@Ev}XV|}j79~FZg#|6uQpcQA^E7oQkUyk~~(v?L&_yg9_ZnIxpD}!~cWgL~HvFf=%dM_)m
XpoTjk(kF?GFff`1bNy{)3oX8V(^fc&5p^+dhVOXjyE1nO-PqBPnzA5ja#F4F-e@NeUft{AnoH%<)1>;Qo8s8XX!tA(AuOGHf`C|
;}3?}6|&yH8fa#+Gazopfrh(_);kZlZskp29|8&)k~d%*7likm#6sQR4i~qf@>V$xO#@=$>M?2*Z+%hQsb}=S1YcQu;#(Lt*06kt
GuVT$Q2NV{@2ron<kD~%W(eP6Z#T3YmwMYqw0I%qonS;vCXm;QhSx;9gz4~6x$&b#N5}~*;=;mA62yJnO{%>_JpKM5cNc@p(E66R
MEc8gPBYr)UnI2B>JC|AD|#>|Ni9F{lbTetiEpNdQ*>+{k#{Bs?pUih6|SEAQE(|~qrf%s)usY7k`DP0korxKe-&kNUuhwdZ+K!v
WhC|TU|Fo@GMAij{q(iMf@e%>g6$q!*S5H!<@F(|5QCpv;ImwXhik{H5x6gJj2SOmtP`q=f=z@z8x8LnAL^R7V)C=3)(<kfEZSYb
9^2lW5!5l*g?zdbt}2a*S71*2q8ZSrXalmN3I#m8_6i2Q3<Ubs^%Aflpo{YxJ>bSog@4Q=auW(UDuvF%@Le=SlY+0k>P)#qZ(;~M
x=j$50u9Kx%{ERWAVmr>yr51L=^G=a5gnv(h|Wg?<5wg;u3Gxtc^7#}ikT`9HpzQsWoMp&{!y8B+aFMsd(6^{{w%qNjj88>&tn^%
=W9#9t=^2(fq=@cUT4gH=0|PSU_c?LQtA?@*xN9k+BgBYyBmYSEi^~=7IqzbU<_;=`^G!qwdan`fZ|XvvNO2?!l-35=$<q=>$bZB
+*35e-=L||;5^8!g3&uKJC<yhTOupC-8u;vMiyW;;)cn-+VSDpD^?a6+g!sMxM>eM@RE~sD6K}DaxLy&fgW8kvJLFN-uNCDsg0MA
ul_m*x7Ym&1yHVD90+!xUqo)gGk*Q|6a*f6m}}vi_=<M|s2pxXL?+>&G$QGoU-MJ9Vvc=b!$nC;XR1s6!c4?&{VDE?X3mO2!blB?
O-Dt5YDO_CF#@8-qHKs>TxU0sMAS+RG`gbo-h-EHGXioiRT=U0Bh;S5Z+7DdSg7zI=~x1U1;!@_ZcG0{`CJ5LEleCgdEhs^I8omh
z(5@<&zffPw?jOY!t)hp%8u!>L?!D)78ETKB2<GyhnNIJSro3qk0N)zHbg_K_|NoYbHW-KSaf8dn)P5vvjHP{^U?YtEIYg*G$yk_
UCGoajD=eP_V6~NX9}5`vM9=x?O9NnV-jY1TA)`mJ)$C*#X)*Vi|9%&P3xy397gHG$5xkAfEafS9Q&)*ymKn{1}@_c-TSk)xjrVG
#|;A?=rR^wk*6bckVC&@Xy2;k98J5e?ehr`qD5}p=%!dh7X3`9o>!S0{vzaWqkg?lp(OQmFg<T#SKr(KXt2t&W6I%3*MZ$?o@l%k
4$Z1rDjsWW#`&$A-{<qG5BcVbGm3)7l{Q)i!Td(Lu1E9eLm<csCH&zfibS3|k^{u+)8?ny(e@zAd70Ol`T%*{+Hq}5s1_qCw%O+(
u5Zrf1~N~HDUQ1R!J~TCb)S$vZykM)<*|$a%R!TY&@h`9G2y(L7(&ily?5hF6YzUr*NMv@HZ`YCt;Y56<pXI^M1+mUJ9(DHya{YP
i1F+={d9v^AuwVQmQ}a^y5Z(?Q;noZVGDvjbTrTno3nae#srhhLFsoPwZL{U2p2)8kVj{(zSp@OOm_fpi*>0fgb8yfZ!^{a&Lc7P
n+alC15AQY<M}s1!tTxln|&ffDp37<K&AM<?~ZkS(rf$riL8=IjcO4XC}sjJA}RfvG9wJ}d*GGN5vlL|YW$K#+iSzlV*e~RrO+jh
Y4uaPmzrTXX;#^fV*F6wx~n#KF$m!m8U;+Yv%9DjZdM1+HVc;`BEKd}cAyw@<$qfD>T>oz#o0x;XvQ;uY>^>HXKrh#Vz~D>)uxFB
jR!e}`&~)~x(*`EK}4P<?f(18Ga;hZ&xWi_;dH_Vy3#A@Am~x2lqr{Dl@T39pGE474yK`%&NB=3D5uWT{BLtVbJd;ljuzwgB|UO&
pCgs@i(NFsgx-c$7Dw*J>$ULt{?CsSfiyI!Spj$u_gcp9f&%Xc#`P+rysRB?wjPL0d+ihoXHD0R(a+dZHXs;|WJR`+SVLqymP5Bp
A|xm<bu*qBeC9KK2h*=RB^+Q}m^*k-l}+Bu#fLxR8akZ16+8)T*@CKq8zY`=X(2ZTdMq#9KE_Cz@sbe4IC0A&_=dme7xL)hpCWg|
NY%uFCT39i7{3N0hqmBFqEhqeX#v3csOJ2}TI<&2v73`$KgEGo;6a!rOgdk|AJjBAtB3|L-G?>;g5cy5-axT$=o>H!0Db-xaGg*4
q%K&;PaPhpcEgl~Ts)#%d1TfmqQ)DGmlWwWrhT>26kruBjzL%#yZe`6W*NM2Ng7U+<uLBzDmea)tk}^QDB(8u(UpR(qa_Cq_Z{DI
sk!r1y2u)b+^0(`wb=`wKOd@6Y$^;axag7T?HF?g<+=B@=aj|uRwR>Y+9`08-hTV!anc?Sw1uw^3vFo)FkIPgu>_v8K1qx7&BBD7
{5KGr@TCnJN^TD~Y&uL{2?brlbey)|FlG4xb+;Jeafh~Ep9abqb$sJek6JE#5)t&92x(tavUP7vFJS`_3mFqOu?wPt5T6(;&1GV9
(@#RJB_ObvUT9g@7yrR`_(oToRUgC@NR#cmy;mGKRLz>9?iY-^5jhdD4iCE}j-G6uTA#X)EBf2X`=ou^>TNe(KN<ONFaouvT?ulL
d^QXKKl7|pdS_C|_4>smIEuMu-Fk~6$!cS+DuHrFrL!Y*%#jLA#dmVFo}&5(h}d?fA?gHzJ+B8ag`j;$8w^Q0em#&@4xUUr3vLbZ
yn7DBeFke~G1R=bh=b1fGOKZQ1OXdKzsoQ;FCYVd*k7l1=_NInQm40jl#{ckPvXljn{{i-Xu>tqAZ-ragzYp!+qS|}221Qfejo*{
LDNNMq2!EPdbHWOr~>Rm-@?D`rlp;vBKA_yM!XSOtewSM-spzF*)CXCS2dJ|r?VrLbU6(5emfWYAUr?&$3v|LPg#wjB-2Wf1lWEf
*6wZiYS+yfbYAEk9K;XR`r0{^&tdwdGrMkoc=De6#!?v|K$5bV&ZL61T=ZSSfRRpyt!4E7S^yr7J06m+uS0h;@}bboRBndGPDHu5
(*z_GWU25IfDYj+1B!8Vx==n!^Aa7oH8-;|8MjWu@)BU&A4Y1a>J;WB)^5Z5n+JB-xc*EEh;P57Y5Gd@Y6L~Bt`89p{g$$HXnk|T
;fo1+1zXa7jcxla%r#N!mpWU*Ya-B%+~+dRs<=akzl;C??36s;QwzM_E}b0+3@-p3f60acFt;I6qbU~S82OPEOo?uE=K=Q905ynK
hIqHif7wH+(SgfbTCFhtw00e+HAsQEnN;|cH8xH(iF|fzHTDW%$79pef5zQ{(ooWaEm5B&kT@CIL6vCti;`w&T#xv-xRIdfp5(!t
XD>E$6%-wF?Shn+%t$s)*97M`d8r+;+E4VzHPw1IsQsAck|B@2hS{tHj?Xyz-GC&+i6Kq6pe(0dMV3z(dL4tI#rEQZq*5S?B+=b_
zpivWdh1fDV>(Q7f|Up5SI9nK{tOe4M+kfc(8PzeTM0Lvpyz-1+eRMkW5uSeZ6{!YywPMW%H}-`^fT?S>Yi$x4%RE%|1d?6pPQ27
p%B$WwN31De1YwDS`n$d5shh(Ut)J0aWHN1vvBz#yMhNB=Y_3ueAVX+!g@1ofhT8bisxtzZ2FCRS8ZD>2X#NgM)^3MWTsRGa<@#j
>5$2XT}3<x<W-t>YypJ4>UwI{(o$QMe+`5RS&MOm+!~N@#(q*N2PC6ARIpb$p%irXx#?s>ikrq@u%9947#=^Otd*pT#|+_mAkRp<
Y?QlxU{C%bB$WF78@y<}(Z|Q3`SRZ8w(t({wN^=YYBKs)#nk2WPqR`%xa~Q!OrWsjl#Y7w*c&wqBh9sxv23{U?#qV#x{1X6P=Fvn
tfvZt-aEY#n=eaL(}B~r3M9d{@AMuLTaT(=45=G&lAQlxbSfuW$4|f<g!4z9xe2<DY|H_`<iExt97F+?fYDrrC;J2Or!F)ag9VSa
Gw$W&10Hnpu!nXEjdyoMY}$N4eH<ZPCFiJ3+l)fWI(IdS#eOjM+DDo=0GQrgvPl~~<EO=bOH!DV-+{$W9>V=Gj<5jlSKe*I%3B&r
clv*ybWE~v<RJH0j($R0j!gr^zTz-dRqeA|McCijyUN%=92&CLnpY*lm1J5$^tnk--a0-b4aQOg3AnAv^+fZW6jFSo)pW0#oN8X{
8+Pu_Xa03mj(IVqJ!M0EPCEz6`&?icdewr@y3r<)2E*%*Q0M`&rlPjhGH1Q$Y&8LjmN^I&CALA_(4}c;L6RPtf|rW9_;{AGmDsDY
5)m&*!`a5hP(YYWC#@Qn=oH6^r&r3np+;|Q$Z{z;bRUFxP*YK;dC)-|P~EH5qpojHr)dtrlBXQ^Z=XyApAIB)EzxY!T9jL~652%=
gAEGd+k3*#@18aCZok!&yxi+$et~LC4!SpzAW)cFn?$&Ih5gq8sGfaJJXlOq)9oy^dD^At(SP$6(^7J#T_!A5h!M95Om}JoiQ<Lp
j-b{MTPDLny7ca#@H0s}nTX_3G;czEy>O<s-~CsxUrJ-yxfGbj_l;RPMBqds6NO~ax(w8;R9Q+vm@4eJ^$$VqZgw-30HU`lV1lzj
j8Qxzgo4JEk%?S$C!pod>oBpwf$9b07Ur0FD~T^*6p#-c2OA67RbbAY(Y^$*^*I!#S-7x1aHs|lN?Tsj-h@ZdtYgBJZnWPzFzRb#
ivWo@#godm+FflY3fy^%6{{P^cOeueb9<+%c5)h*qpJ<!0=?(E*Uya9$()p+==blt)nh-DLM#&>N@#}(U1Bt<3yFhUu7CyzCp{7W
4dDEdPIc58v_K}hzOSMJ7s5&GS<-w(I1xq0cv*%~FEzv|YNwX-nXoa8bZ2~~EP{3?PvJ2r6#aR8(&!*LK5Xlrc+4W*YT|D4Pa$VT
TCw@4uNfM)ED=K}5uDLn^vg%TY@+qo3x6YD<9yTk!T6qhpIfz4>;gW>zzWK&%TQ&WT4dc_AH7pT({@E-M1uuUm-zx6>~n&9j?xp@
p7hG#=uzAx1P579@IRj!1pu^_Q26&FUV@OsVbO3#w}P`Xm}09Z!+V)2uX4wH(s|lO(cgL2Pg`U5Iy46qMzg2<*|&4K$8HOvVK0s@
EE^kyIOw%(z(Z7cq$*Un?H^w-#MP@;;e|TG1cKN$gDl;j?IupyQyobOYo*qBd;68pxtLS<e-fxvB53(euDj94{C_C$*F6XFKJ_HS
n1$bdGUELqIRorthi2su+*g@3e$^n;WfmCmaM_7Wf-Q|Sqzx5>mshng*x~drCq>TMMYtb1LYyGA8LA7F2v0w_0l}ZMRcAGc!-m|a
|E@kOr?%^+RTW`RhesF`F=ZhL@OoLc!y=tX%{8!2x+2S<vheR@W_BwBd>EHlU^fu_<?%AlW(uf|%&cF?zU5CmcJPR&A7VT&skgyr
ZuOgjrt0FYvBnMwY`P8(OlAOkX@pbOP#XX)r)WOHuAC-a7RqG#y?*^?!-HxnZ`NH_M*~)<BlSpFvsv}(-xLs8qRyFE^Fy>vx^Djn
k@@tQ6qWTE+UvX&CkLxbg;lgY`P-}+SK$uvKPp#_3P>pKuHR7tYp`4tG@xY3_67+=pb+gC*>2*5q5Z%~v!fJmHQuGKGVe<TNMTgJ
)tFtG%`PD8xdnmS-eazDL>@Tb9=%|d>m<KbJ)w1l{4wM%g%{^NFVy15e=%i*ueO0IX7U!v1(%l&p9{+K703nlce&ueDHRVT+Mf66
Q?D&RB%qx#kyfIkVi=iRb_9+-nBN>+p?vF%Cue1?aQzz>m}ACy0W5#u0T}1GCN+wX&)2gL1Is=l#R9V^!j(Ybj1vJ)(pxa$GMA10
C&LF0@PH`fTxJO4ZYg<mu4s2ikfsxcnI`yKNJ~OSiB#L48Rm|BQy6#4Ua`ojXvGy4Q7JJq>j^#i@i6JO6JUhtQy>rCx+#y>37lZW
;_AhIUFg>~-cE**+#A)qfjq4~ftURaXw=90<!$SRUVsuhCm^~`nYdJOueHEs0O$vl6K&h%1g#eE0J}rQy`~SoUzOlEazYpH+kYe#
8Iz{oRI>B#!j$%Pfh(P}3zRI(G}-@c0}x=@udUj|33NvZn1-$nwI)9{l$9xpIyWz;`cQVc^m~P!S8+2DG!PVcw)!*ASck{WFQTNr
`^2(@r_Kstt>j4;XRz}lI{|;SXh14ZNdQ+3yxY3q`GjG2u8>(iN&F!lx59Fu5_Gk%W<ug>16t=Z=2plK`B8SJ_YzYPQq?BBu@&4a
tnaPy*mokU9-!xE_iLyDVSy09TMwe6ka4WF*+X`~E|qp`j=d0tX{wh1_}zg!@UPJwx1zepA)!SlA)xh{Q=F)|Mk&v;jeg$v@%<%h
qNvAq_0$f<tH~NGM8D7AWJMPWY6AdZ*H?Q1C3l%em+<QnI0bZS6siyq?$Z{Zr#$a)_ajs@nxT275d8!95#k<jKyPu5yT9uiRU^B*
<LfUkNEDZV{``C=nbTrGwa$Z?&`_dCJw7UlN2y+=RuL~|VYs7-16mhyx+{4oeB2>Rh&pv{w50!meCZgM;+l`yW2KvFIX>e-39x|G
JgZHyX3h}B!+j_}qHG?R$Mv8une)tE)Xdb+j2IQh+3Y+vJZfxJiwnfsA}X=u0+2c+|Nr0$WEUFH+Pzschg<A-lZ9TP_RLz2SG9#P
k!4!CK0Y3|6yU5At=B#N%nJLdW~*QRz?`Y%lasL@!I|w3HPffT72Yu}0evfiH^@zH8Opzv3>J|eI76+7+-MdFCp%$t`n0)3dBw3{
`@R2g%l*3J*`gRCxNiK$j|a}5_2Cl!54u+7ISC-3^&Q7P>GrFT0$Y_LY03*zsp5UlEgq`at0FN7x)pprt%rn-+(TK6j&4gFO3&1a
-6qMF#?4zgws~hbyjwXKTK5FAA#qQ#erBq<)=F9ba>@7UwjoqK24bnh4+tx(e!NN?v_X>W${MH#$+Vec5Ox4n`$K@~j=;aVrvH_u
-sAcrhmJ7jLX?q1iH7ObZ3@;xrWzjyD_ms~^R(x)M@^bQO)FuY{~aIuGpJLTe>=3RgTb8$VIe!M%`ty^ie3))e{qaWV&-{b25}f&
Eb6~~Uz>7~p-lXwqnRGL5OulaOC<n~1S$yHf=wm7p3`yN6N%yxNqriBi>qCi<2wayyE$GuT6vNk8E#oS^Kj+h=C$7Zh1PnWCr%)3
Qf2*(8;=Ln*tX*575-(sjfj&z!q$hS`*wXA&;1TvRX^9YUg*24^q3UwC&S5hBBUl>b>;}TI%zcqo2BG;Q#FxO+Tp1XsU0H=cv6>K
VOFHlmTpZ<k|Uo}W=95HqZmUzd%+Q3$<;~Jr{7W2EGdWxTy(8UDUHxB7Ln0g2=AC5au}Szu(5KLx|X|gCdjXAVb<K)_Z=1h%<&=b
?Gp&RrC(kTUBLIeT^UCacis{{^KGiu-7{n1M7>wrfz<WtGxAxj5%FA(wWU;{TrSJSkD2z~tM5w0vj@J2QBn0}gK<}et>>yJ7%rZn
(e14LY5)bx*w&GlQl-g9C^V&Jvc&`PpYhGdLcqaN{#?S`rxL`F1c$I<R}B;0-hI<{TDdWWtipRX3}^yU=jK-m5b#z%&aCD7TUC!}
O5NEb(?VUAUF)?*9c_+>G+M_8#n>zd^MdcyAyuibk!HS_8G}rVcEC|7XQ}t)>w!h}b9gea06K;4-N)v1q;x;Y@d7G=(OObo@8Dba
gAldmSMzjFJ-Nh-P^pW6D(MR^JQtJfwp#?R_~;czQ9PSKkmA)bk80_Qm_rn7dh>&8q*>I&kr`N=u9&X{;pbk8c)p-N5}>b@$`BzB
P}ElWG3Hg-GSXzk0aD8~#CF~@tJ?!`-WR^rV9*s!fqE<xr*5|UG(Q%i!Nu0AbO0XBNMc?+WUimE10{6=1I^aVQAq7+h5HH?-r{p+
oO<TL8J>m)iW(U)!+uU`ZFAI?pp{)jHqjsvB-_Af9N#Ajhf~RzQKBWH;~Bu;^y(iGY*nqk>Yo6SL5ztV>IPav!<KO8J4cE+2$!8t
o=aM8u@X=+VTP@mo{J%JJX%j@a%?DNM@$gK)At>`FY7@-YsG?}e<*~@6qJ*6B1$sQ#a2odKY1Kr)Jlw$S-Mr*<>ybWo()%~tiDbD
-1^cC8zW1(X8rAbehdNS;WFAC57&T4D*ImC$p+N8>r;7i-GY<)#{Xz|c`;x`72-xS6lynrh&cLtWJ0?4oFT)2E}R6IIEkUwPA{7x
|DNnf#SYIBtOR<6mZ>tpk@Cg_iiDb_{oP4OJ-~#I=6`&<qxGnhput%pcY%F9W*aPXQGrUqP}qF7fA*#=X5r1W)5{kZcJk7x_wt;c
FivU;vtH?nNc6C6i#hdVNM@t^K6-VT<_!?tVpTMK%`e6a-*1D-sm_|+m&Qjf4<;i|j2Fx^Y+*!}*U_|x$?+ocao_9H4PJETA|A@g
MyZ`(nv~p(5eJu@)Y2gCu{9me`5_Lafp>ikw({{>?S63fmVSV%;91!iRML{6XM*qh1F^i?kxF2i(M)gRrS$|IK!EmBtOqJAZ4twy
`{6B@obR(-F%=+XADZ~=fyX^U#rZOPt#GERk~tb`trk~0hqc7O%Q?N1AK|XMOddn54ITbm97k;1LcjzLRm9ktUV}wz7aB<p4pESB
9n8|0XF04><bIGIDh`jrg-~wl*l<EDF*rQ5;M>@r=>dMI2taD!d82Tf2a0Q&Sq8&~hmuJ=msNH{bzH}k_l^t$k>3D_(J7}v#p3#*
62)!;))tHleH}Jve1h<B$_J~UEmzXb4Lo1Obr3-G5fUTBn+048tN3^n@fhe3#O1t01s!|158d3zc!jK!qb^1`R{&hk2_3S*$`3SX
edk0|>Q2jBGvR{hJHMC+trQEhgci0W7b^EBB;V;>Ma0A`bXk`d+%7fbocMNIBOZ?+I=Ll#5Mi04FZ($|=yQ3!6*gcf7nmtmhlCWh
c0-Nqn^74>kVn6E4X#A|pf*RRfxqytHb&;Zd=rF8yo*7l8_>=>v81L18~B(goNz&is0-ma!A&d=uI?cSn78rhdKvX>(Qp`A#C2Us
RCEeQh7QUNMwLSBee;)EtGHGxZmo(GMxY|qr&gii2~EovmkDFZ-jic6ddE)NDR{9}l=R*uOP!V*Qt2o~$ZDM*7lIisdbb%SxTlih
sF#mae?<bB3CTVzzsLnjNJ$2n?78;j?edyJ)bWgbpB@(-e9TbLQMzUtK&qJ)b=32(t?ZgBO%m)+b8$yKNQBZ-UZBmXy1=go=Sa&M
N93S?(y=klbQ0{B9j3uep0w+&d>yUZFd{=O-`SBB*dHb_;XjePjSR(m7yh^ivx93i6l#OojVLC|ygG2x<}inpc1TO9D;<Yb8XY2r
BD8_N(7p+bcZM?!z^chPeR?&BJP$;klW~tZx}72OQ)MPd|CWBe0hFt?7%8mx0kfNQzQ0yI)qs9;5$+qj_`0!ih``Zge(~=zJeQN7
4ksL>t7Z%Ce%{Fpam~R)m3l{wp2H_5oo}%-@tcki9{d5V)wxV|{@O4%1>s0X0ZdNdo-Yn(N$`96(WbBFa0I8jw(1bUJH*YkV+KIM
n{&e&+A#JlwI(JhxL9cddWFeoK;wG7<%mP{17c_MUO>h7_J})7ObW`{NGz+rA6+!1guwAwKq1X?-zh<kPIao{J!G2a2b7-G^kTNx
`S(RusNbJ`S$vgU1GYWw`c8EbGyR6nEM^T^1#;tq5BWk5N*T-5pw!$S>Ab>br9+C^?Nr`EcW+IFnBFZ^^?K)cwu4;q$fk~TJl?U3
ipYvezAUG4oXhsDC9;RD>?!{U?r&w)vEchN?3bs2owfVzC829*Y=6|a3Rh(1z+L(~JZt05&?uXN(YZ?u@jRk|vefpTrll4I`%5iP
C!zC><)sZI&fGKL-Hs4nh(BJvIb(4vqK3)~{E*aDm0w8Ee}F*7S!+Er5IUPh2<VWjiu}9-Kv9T4<#M`!3hmw&7Yvm>+kZezW($im
ZrX>`aPDEJKEokZe=&ONoKSVBofSwEo>m-7x_{+8o046Wbb<BXe0zkQh;3QZ$puJcE{y1grq*|-F`Q&v1T@UYK|~!EF<@PX#jH#j
8`ri^GVIM9j1ZiD;qsUl0h;yJI*ecF(M`6*lw5Inb!Q~xUqOO1I5wgvBNItGlw+h8QWRy|{P1x0-T?JR3la=y?WZJrEii={1PHxC
aVn&_^XnU)j?{nQ?J#E_`fBwsxnnZ-k@1eoEkfw9En7{Mbski$Onm|F(wH4e)_w9S50Syjw`T{^d*)pt^rJUF732CUY1Xx0Z8~Iv
B$<R(5Ma3Efybol2raU>%{M|`>i8bG%bG;-ha+wBhsP)jXcEu0GVvq!?y%kQ)YivOeS4n=HD{hh{GZ-)&A)e=_))3`{ocDKNR~`(
?f>?l4k%1;4MB`tb1~ag|0VLeY#=PP&^fmSCLg3(`@pzF`l@NE_lUu<54O&p<y8!#yNy&RAwh^W=K<zkFT}QL%?DvAPE@i${zz1&
Ado7|1$CwoQ$9p*LU$@$JANq|P7a@wjg*S(cn9D5ST*A8m@F6kZ%`XPHOWqt_n{~c;x!fL{8Q6Zb4!8@)K}I^0*O63xDs(DIS)rA
6FcjU%%@Rb{w*K0<SLN)=%WSxMC<HGg?0W(#@XDrn**KU1Ln0y{y2GbVEwYNX6LlN%i9G5=t7TRqsSR^NJ8C2%xeN4&Hg;7(!Kx`
VR`~{<)4n_+HobXybDw!CWBO9MsZZ*HJwf~m5_Vl{~|2rYr(rHjL?zp*lvi!>Salm&h)jkWp#;Ac;7-JGH0z6(1;N6LbZ$>qB1>!
-Try|gQ`@SHj)WMRG1WM;7YY1C?b4KpvK1I(clc>_q|IV9PZyH|G<Bq?_{1`$t+o5mw1BCM1pP#uj*YQOCv*5ZTbK^)Lqnh?1Dtm
4|jfuZ#UduMkOIRC?*@5TS%l$F}2hS@n0?**7CB`loFc#Y}WR5dbk*!jU>TZCSK~ORPCvjJj?HHfMZl}hs@?#MO3ws8h{=<RY@#?
7N5k=IUH0>BFNhs!m;f0MG8T+euKYPGDTULt9~BROyEg5nkrfAJmR&D>Ty!%brQ_XN=uqa4rxIeaZhMSt`B-8h&n>o`6QEqU*4Wi
JgW1WLwt*}Ej$*zZPYi#b0>6k{2>J6_mm6adpZQTLJ3l=T21@+c25bWJh-`_#@A_<7q@J&$q8wJ@sVBfMq7IKtgm*$TQ4YZd(&rR
SohPJGnD>xBfTe@%Vsw${88r!51;Jewq!YZ^pqX^&2+HwY(!uyxaEn}4*B~|G)V177auvHjRJi?sfdY+NhS6K5YI*76((?EZO#Zs
MH0#}JW8M&EyowZgDBuSCVLlh1f}N$*SiRq)>Op*UXy8w{)dP?2{5;{dmAwWpm(+(iz-uoan&+8N8oWf0yIZ;brxlSv;{7tsoxNU
r`&lqu15_?8oT~j>p}@b<#4$0;>xyqNIFemb*2UBQYsMY)*t!xgad$0L9LIXn0-6?5Y0?8&L$_dWTB~RJ%?XhhE4;?BB-c2G(OZ$
l_xn&k~~HxjH!*yI_(*oG^w}OUM&rW9K0UwI7!MK3`HvcKHuo8v_<1eA}=f61GQRxs!mcS>m3nzM~<qxZnwUnR!$9A#H@2_>xPhr
Qpyu$;_W%|@6}5*B$NX3TfcwK{TZc*UY=m;MO~c9$f_L^R>&Pfg0hDdfqgr+ognWqtndgXG^3{tNNq{)fVxUjk$Qk=Rt1pXut;IQ
>kTCOcLm%Hw_G$SC%|;}Hw#3IA9cBJ-DfAzNSDvI?B+=yc~E^7>t&KF4a3*o06&|xXE2$y+}qHKN%#Wqf$wc=(USM;@uA@;#UT4N
J^kW~SU$wk+`DjmQFZ(gw^JX3>3c(h*njGp?|iqy#PQ<GuB!!P<W-{YI}Zd18r-O%j(?{_^qYVmkAj@^FI<E|_HV!JZG)Asfa~;s
2~?-hK%{2OP)-q)3>c7+^LE6!6YH;QG3<ts)8Kz+Y;S6;0m@rp`^YnI;C=m{-+bwoey<8U+!{wdHxJFP^9_Xe-YUvzdUsuVr(XCq
g|erd>|7LcGkL|~U}5U*#MM#B7QvmDGL)9x=li9D4&_87hMpHz!%+81pl<pggy4gDQAucWAKSw@vN*qr0FZdp3@b&?WaMJs=G-F9
V?|0#VMsD9;_rOsnPGHLZlAZ9Dn!B|Pv)UCFxUAYeFBx$<@Si$y2ULrP~eo>pEOThQ*;<`oPgE%NEW9W_i)v4#y<4vwuJeN__1na
E89#N)~hmNMEN+f=Po`&ipfFtmiF$=PXN7|9LLww<DTO3O>9LV(ONH1Hj~lRt4656$mnxTn+ph_v&tu>6!sD>yzt%J%`5C(%AvUi
$86JY_HW_0ZY(Ge5BJE^E)X0ZQ=7IXf*5T1by?Mw@BV@((>fc%>B(wth2*PL<fT?z-*-d)cu?gU)aV=^N7pP7bh0HO&N#l9zn*cv
?+E#D3}ww>AVaJ=h`||h|DSmVLIZXsCOP8D2+J*kzk*8Lr>oj=xJQVKzIcmx@GskqL7hTK8$yFeL&FmT_h^=Z2{_OLf0lux_aax<
ox7OW2(+ycm}2prdND%f7*W?>BUhg5>I#$=<>f&c$YcAer!wjMJ^$~GZXf;=6vse#3-5_XoeE(7-_hrdsE7|jC@&VIYo7<-y+U>^
2u90ELCJ|z<sH+y{7!Xv|B=)w3VQIX(i;9XaVv$!@PIi$BsO=gxJaz-Os>bk`~%scme*pYABr0Nhx{3Ca2I0{uJ2Ber?DfR&o*O;
-qc>7NH;e9z+hIMRkd2iy;h+Kamsh!oZ<Uu2g@S#zjwG+QrnZ;C1n*zu24LAU+E7J_PN0WKL(o{MX!Omfa9|iAj!u!Z1i^XBjz<J
49&;o=uzlKC_Ohc6<SF-o=%t{^7F|;;>QH{YioD4$VWC+QEIW3TBw5p26i=?Jq%$x&E2#}#!fmEK~qC-pWv+DFRBE3prRc2ap;8E
cy#*pk0?>(4uOrnD7$8aqjIi<>tQQT6FJA8LQ@7idH4zPVVJ`T<b*iq{5`pJ1!ep*tI5rnjOWbN>Yfg@y}kd>CnFJN71h^tZ#Ntu
0<U=jggQx>rMd#Lyqgfp$^ZPn=1k|3Af~IfXS%T>yy}nNVPhJ-@(#lgUHB8@{+GK03~hY$N~qzsh|OveH%alwty2!mk!4p=UG6h6
*^s5$8#2Rei|o##r<_<hn?hH-J6Z@T_3#(&#lV<QK$6x6%Q*cY?$H;FX8)jn@U<6cMCa>nPtRAZh_9lB1D+kj37v~cDR@g=tHRO1
j5LVxL`1J)eS{+?Xcqak>l|>xvkOe>1<sH&Z<eB}M&K<br=nSKpvBR?z20|z*Gb+wE_8T^EbF~+K*<21EPtI<O}j|`Qwc*wpkeG8
>Cu}Yfb6lKYKVtYS~W9XQVtw_a{{@DV1^Dux2{Mn5vK~|Sc2JkHy=URBlo_WUxJ4OKl^`7zgja!y)f^%@K06U%5X)rgOyNu2rJhS
-CptO&P5Dr`K`gVbf;7x>^L$pe;s`m4g9NI&8GaZgq9)w^8GEO+klUJEEx^Y$@%yOC3I-_Rqo%V0R)!cSK!mAIxSZ1YHPSK4^}I3
of=46nn2&%!N6IZXX>->=n#3v`{9!F&Q-&M;BJ%<G!!&E#e(78S=a|(8CFwX4F-|(#G_yT<sbvp&fF3CS57SeD$qK<JKswnv5C`l
e{ddZjOXu8Cp1!+y91c)U2eaN0+}8^?RuAtP=wY)Es`PDF%m4$8F83uW6p-`eVvIw?-#YOXm&QXDbt%C6Yg~TC*%n>R1T?ciCme8
+em?Y5k-4MXJ;d3cuSC`!<IOxt2M41go8;jJcYb~rkDyd5iv(Ungl{-M|VFkCl46kdVT7IIacN*+;io}KdFvzf^YCajq^|`%`7`N
ag)Auz<MOUvox;pthQv)q&I5o0L{6liK<7As_WYt9b&aY*{sE$MU+0%OhrFKC!{ZIqkHE2Wu<fI0{<=qLCCy&(wwXV{R_V+DUXUo
C#dWk&R_2<$A#@#X@0pb*~EMVZXMCtc*pe?E6e@mO02^365%g4&vZdeSnJnA10xwUx)JEg19Ea98|~MGmny{-71va+REbC+8&LbM
Ij8ekXY|h6eo_z9T&rPs(8Fukrn#tpw~?Z*FYjxNBv+NI{*DI`PI8geXwXbj-Pyn?ov|fw`&Ow(sI&grMa(M7XOu>q_evu+9A<wM
Ovk71ERav}z>b_Yf#E(Mit<)^P{-SbH-{7j%?!~#DaD|r9ZIFreZM9pNPx@ubei=_FIDn>UbS!G>gsiAXGTPW^Z;09gGo_F6hkZj
Z0@Br9CUO$Tkv?MnQ(~hVs?t%uHiM7D}}L1dC57~V$5fe`%05s(|#)Hk9)t_{E)+TTwUS-#o;3elOHudlgE~5IGpfUtMXH6+6LIu
dLidQU}iW3wqc|L&CO=`_0wEi&<r@qP0(1xt&hTWz@v6(wR%hjbp=1Qlbtu1cO-a#;7{1@0+!)1;oAz!acB0csOH+eQ_A@*ZSf*g
zezR`!V&iI%;zMyov6H*@|qx2ZmX_KDxp>S6tLg~Gx5DS<dP98Gg4k|OH~-o&Z>*Y*}q7zZ^C+Rm}4D7c&g0bwaX}8c?R~KAoGT!
75TEBKy2yS>SH;Jnl4Ej5VglUKo$~cf}0>zLVMk)nmp`Ni^6zI$g>%?W?W7G1>^BaUP7-JU1Z@_N$GoS@>l`r+Vp?I9fJ1NjFSgi
)n(gkE69S?{d&gs6tj_xf<9@3wmT3Aicc~{m{BhP%`%~N4dYdD@98<MVqnI;<FCEOv<F0AkH)JT(EihRV_i_~V#r#Q+57Tn|D6)?
ViCZ@wU2m%^4+@7EdX}#xIk3L{I96jCqibq)<G+EE}-X|!QLq0FQ1*bay@wjFl4ECyzy$hSY>rI9vSt_L2X{x!1exJX7N9I4AJu<
`<WcFGRCU?N&R@ZIkGh?kCY*i7SP#maxh9JL*NARDFXiEd>1Af5_0L&Iv@(L%XW<pZEH1`q}kWYSbIZ`jm&b7=}vwtXD=ZZ?=wpK
Z}9%R00`V5;WUviNr9^nj;E}p8IZf7yWB#1)B$};5loz*hU;Qq?@sLEN8(o&pOD`vh`6WhWIQyfvZCQrN}K!8R@QyXf8Yt7&ngyd
%1xusH1T<g20C5}R@SFb9&Hb$gjGxy+cxE89C0U+qZ@%*?|KmI<E0kM7PReQa;=N4Orj;KCq6_sj}Q?g>}ue{H!NiGAczJFX)*QY
Q#g3&i<}F}072tSz(U%@$!XsuFeF`p*P`0#-cTWIuF43Yl&9#W8CsC&Thn-9PFFuoR0<iLABc!G1;O11Hy@R(t0hMwX#9emZs-$>
3A=GU&B`(Sv>ob*btVLRceB$n0S>~K>NH_g9)g939v>#`Hyq#5=}TAq9=3ADuJf#sB15C)`WN6>LE1B<e7_npDQb1g${BskB%u$G
{yH<l1(x8W?F_?i%Z|%Ebw~(go>q2MA<=J9;RQhF5|-5T0R-2sMV^nI8z30bV!pnJ8(5o(3*1*!Q7c_vP=0K%kE+~^(dpK|vi~?o
ZUm^P8r|_xY$R{rnI~Y{3J~1S)dIwymFBlQd7OgWQA&j$9L7B^CqRRmR1i|CqDpnmFTlbvRY6tOk^U<VGFi)_02y_JB0PogH_t0S
Z!eh}j$-6vbxlUE%H<WZgmK#c3sah*6B{E|SPQHQ{#%il<mlhxrV(d>tpMfnc*)ayZ*wzUpHf7ZS=%x9EMf1bwTEAS3Q9s^tXWHQ
ZI7DTO7UEhn3W41T`99qfKoaoJ4>W&%?@kp9XJPI5i265EOD*I^$Y(h*@?2zGdBoT9F%z^)e_3w7p@14MN^Zv<J1lPQxZuo8JHMY
%fL+Ti1Xgz!s*8*LYRrit@=X8EY}KkbaDr2pONmTAmn<t8&+}4kub_BkK|0Bree)D6mJDPW-_Cv!We1|O9feT;W%L`>|eYF^Z3qr
Ll*x&!bCk`7ZpEiy~xgQWz_CHZK`_h#F#DGaj-@+-`6hB$+TAFM_FI}b6-*PlK&O{#yPTOW>dbz0N&!&T=ri@#35f&V!vjT^^qUE
3nN%|06*W6I5K1BH<!*-egA|$866+gB1j;qqoTW4hvTa+9FXY+>t8~KMLKB*EY1)ro+w<kJk^T)Lf=c(8mKm1ixoRtE3nZ4T7R?S
{Aq+^3p0U1AJ<KT5Cn;vOCMC;RRo$au<L<#mi7W7t0{I=m&D>F>Rl5yu-9-J3Y2qYce2eO4o!6*-xgM&Yo%b?=8@NWl+ss@`<#*l
(K+-0jvui%MT@a+dC>rHJ695FE~?RQnA7l*A<c_FsGs~Cb!cwvG3Ew<>L1+!Q`+D1rOy<N0;$7Ps2|e@+l8Y#E44b2yBC^^j><lF
FDp4)b)RalD+2|v;|&Nd<ib+AaPaRS?z<;q31110i%Ld<{TGzybz?{0y~Y3rG4P>A8#>HdtMRvTf^geeJ<3SiVjsFDot1(^g^Sjg
b1PJckLPz$hZPW)S5YE$?t6LshQz1@JH2=Ba`H5mly<M&ny;{CZY54P8-OLg%Q0d*`^n?2<dd~F>!~)Y{bd!r1mTlfy3e|#EfL~|
Vn=sPZ{I(_PR2(lGtk!rHks1{53K#15uk;zK3E^QQ57Qm*?eL?xNS8|b0CA#UGx7-XyUI~Uk>L!<Fwj{vLQE_mnppNxeuwBz1bP|
D7}GG09`a9GEDc#)1Z(cX!te_FZ5mKBw+mM@$?J;A+co}&R}z`MTi9=F}Zm{8;fkesHCaWSR9X|C1j!UJy2qzO?vpTHHRW60P4Iu
aHGmREny7}<4vC}jdnw!5D27h2LkAg*5Eu~sH8C_!N~7$E4C}fKpFHDIpvrNKJ!Z^QlD~z%7@t(rthhrgyZ)q{~_XOt(K-}7A~vu
t6SMl22V8jk-S4|xbU&uOHgkQNRGb7%^5H*R}t@idU_HXCasq;Q`uYU$qA#o5mTV=6o;cdUkx}Ai%GK5_~8*!4H#H%G%T;z<q-@l
xVsSJgPSRzGHAQ#by{@h+;-L`z+#I5T+IVQ&H~Q7tK5biaU@&lfL+1>u_7`i@2<bo2}Jv^drKW0M9OW1Ivd@T=eo|`dz#br-^LpI
a07&}duJvKOCY;SQ-);G>Uw@g+4C3dZZo-o;VwG2WM}EZA_2<h8%_*Wm0-({lI7PfwIe_V&ohRFjS8f&PcRicv-7rKnQ*EA2Wu*?
3g>uK*3x!kLt~1$Q9Y15`=WAqU|=!Gk#%j_s3{UsuT+q7I%;$xib7I_aT<ebO7$%Kr=Q4#+kULeamn>U0b&kd>?uv!9sc<D7(Jrd
cCfB=6fn5swr_;v-MtL%!uBV(4P{cE_#(7HE5M0^{gr@3qGH{=nD%~jG^zdtLoDn6&xrac`2C13%x?lNha`g1{#Gm}8vlophf{?q
VT$+v<Oz&8B%KUCq<yQEU-J9hF5dxDa#yAM#m*{LH*rB?pvlWbHhQu%H6WyzZwBxNOCyzGS_%I)mRYN4BNE^<_Y&%?L0nQOj>^+j
NP86R0kosiHt{(oX~U+e$9{^Vq9LL`g4%VjTTnru;=)gUBd2W6MFjFFmj~o4_K)10zX+o>##i;gyXxuir#kXgk*HRAdbAr!T?3H`
TN5z|Gde8t*lcdfp3;^DQGCybM@=I_t)zQCHe~Sw1yLG>%_@eh_X6=V*=67fwN`F@DS6D8we#Dj=LeO6>?Bb3({>31LtSO6me6cD
oQ13^SmX6wiy;v<8R!;B-+aQsxXM$7dwQRO++O^H`s;FKGd?g?wapj}WIuL>Kkbvkt>_eHroc;+?3qWmTU&ypw1wY{Dfk$7ZOZct
Y7H!>(?<EHkym9bFKS89E&wy~g(860N>2ND4*5NqWP#4HX6^~VWgM7d4W!CA=i}scp~fpXTt`t2Thl?$kU2UI$U-4A36i`oJ#YW(
j9p%BcPFhf_k6Mzsb%g>W^6>GMSwX(Asne*Xvtvmx2dcnHB?5{=w8~$y)Jl>n#>B*{$;<{`7z}Dx)*3T?#}tF^1vO>xDB+}pRGYJ
e&i2V*BVq~cH61#Ii{Rux;v(&6G;#pIME8pqfes0N^se||2;$TC~ch>DEytGa&x93_li)3%%v+Jd*PeKrV_)u#obiunGKf6Q}<Xl
1zWfcoI^p@aRELIal|%j@q>+8%<KFAa%b(Su1y{Ny3`cySG3}dra)&A#`yW{-!PkqV6a|6G8{8LZA(q@`_+Kkohu@sY8s{XR+M#I
;yE@mj^SU4nytCPrBTg%D|rEv=lr6K2lSEljjj_q0fM4~t4KLIv})qS)T7qu4M5KqqC0@ah{#QkVVq1Fq`0F+9yS<J-vw^7-Pe?D
hB6*c_6s;yn9KPxZ{CgYn9;m`q2rlIYeOrt4ROaGAoaZ4X``?EKE**hQ97sf*2%KK?J)mKef81Pg{TCHbn??kyctX5-wW!WO9FA<
5p0T<t!o2-f%kEXSxGNOogjgWONtz}=AiHVcGc#bxvC9tDVFO!p%9e>aXpuw3OQAx)X;q=C?WLm88BFRk|14fLfL+i5?V4O!v^Xf
b`A{ccm*3?WA~r66K|#oVy;}AT{F4H;78AM8L_HHfJFQO$nD`lYLJ7nq=vfh{e@vs2)<5mLvO%O0M(ja$Ffae?A?HrOGt!^FkQsC
_}Ae^!-EpoU&Fr|A!WO-WmuybZt*F=pL{yTfGgLe<v`9UIp2UdI8>a-CLJB4p`N(;PIK<y9^PbP(su;H%brODcxtWUcD^l;+kmmv
fFA<YO*Hlp+Wjv{RMVB7cDnN!vVwNbj}t)umMI0Se)pojNj;pybot4r*&CcUm6enwEc6K?^8%xXsB-nvTXWQTT$by8SVAgfJLBUG
EovXm(Ow)L9X*CUYJy$-68{`oAV1JQrBM;Ebn}8wU}T*hQhMR|Xjsn<lV6UyEbzU-jewFm0Ymg8eW=CQ;|6^m7ikj0Fk?fK{tDEv
R33fF{z@raP9Sfv8C-6xDhN{V8TMNjCUtx#M?AA@QrM~f5qeJ`o|@tNNW}(wBL}?tTHAICXmHIf9GP(si(}FDK>Ybr@uqYnfL8uy
loe5LBm*s3_C0VJ{4hI!=0x6z?gAKH{rVw<qWxH)!fca6p%G#tYVu`5zjva@;fE*5H{JUq00S-)!G>1-x(s_ZHnZrYuugp_r6ZEP
AhmNX?tdc^yDFFJOb|@IY#q{M+AX4(UCw9H6DH<eGmJLjBFLm<tr8Q~8Y<om`m~R5+qT7Oy#nQP9GhPrPE(-68q=Z!$=lm#mE(WK
c1Z=pvaX;awh(FNI3EMG;8fg0BGQ~O5A1A>=m1deL@yBEk~&#@R9__jUrA?#f)=|tH32afD$t97z8Kf}O#!)o>G!AH5dD}Y^@F%y
e-_<ey7M~sE^aZ|4Ovp=Fw<ktH?2GtMLxA_0s|kkXO?fcqgT&_!(p56OA7NLfhE7_7ub0@MqE>+^lQ}PN_A#eyohlV6Io%b{FdH7
Zy)fD+Y`oU6Ud#^8z#1S*9-zZdMl$@{O>t9&>A=*?_#7VxH$9dTt}!|8PhvoE}@JY$}RI;VvQ)wmUL$QGqd_DSHZRZP^VCOa)>6V
^SyP?z8sZHFTM;bRiv|BWKfS;9cv96-WV^~@xi5ELm0aVMM~+C%Q$^BA|R@NfxJxT92&JAxRf=s#Z$pIE>?y%=mbDUdJuF+15cQp
Roj|5CAY&QP`NJYl*6V#jy)zPN3ODqWMu`(ZgkGIy%yO6QF0{#^NW`z(D++isDe(DurCMP<`+TO!b!H<SkIA2nk*42lhqx>;S8DH
MS`3?Myp^Rr?6FS`+KEQ+!p1jR?(LzGYmA1xxq{TDcgy!61H*ac>$M>iSU0zuKC9!dV)%le#>9qhog)G^UJE@CvIy%u}Qf^f1{gL
>7a;2fBi6+{p}W)kd#bhng!gx8pGnoMuh+yoh2b-6LUQ8rncwBJl9;Asl>b?hq%>-8~%R@HD*tWSY5<yN#we=qQpRHO&H*0{u+mu
$lJLUEG?N6(q9ddz~#r(XiGQDzC<M2bt^2!3g@>-0CATxjG38ksM=}|Bk6a)mJm{Hx7Lmtcp6*-Te0mLn2b?Axd{QKRBaj_z3;tJ
7Cmo`i$gFNp+d94oJt{sM)VdCPM(L!dAUN9GEdb%x*+O}X6SHBAJ@s7S7Gdvgwhi)lfOX>+O5i3dY>jE=j`p3eZTX4YiCFWrfIru
Z0$4lR7U58Qz3+^dRfMEfPg%%!gPC!W|`w0=#^`?-M5_=SsEH)kff4#=f@x|pk3(*+T}5Y0EGAJz_WY~VDMk^`Dn~s8x79#W4nWx
ydh=T&cIP@9>G7pAzdk*i-+*vqlRWs&kTJTJnlXy^6mE5zQ+fBr^|$wa?r#Hq@Q`uSFt))tgw~o_CObOoenqK@<Acx5EH#x=l3xX
0<|L7{n^=J%PjCc1V=_YLMw7xqQI?i-X~Hh1+Nb&3pW!txl=+f*Ak3RL$?U0vW4Sjk7=R8fP*bjcv3-;_9<)+CD>{5(Kn=I1R2lY
2huMtd$Uy$CWvpz-DOEqlCb$gSC)ZUtd%0?hfoE-(+bBWui9Ie!?&iurR(q$t_T8xz%WJL)0A(##MDBT0e7+1$)L#RSFNx2vdHWS
57mUsUrc@1>}c(u^N67^xQ>Q?3V<R5a=Y<4-l+rrB&nLGWrv?GJc(oIJyvZE^Ckxg)nFEO_-a8R`k?)>q&Xc0<9Hg_zzUPJA)PzY
l6MqC;&hCgAa;Fk=f1wzA6}_9#>=Q}ZGWxCY6at8bmW~!oc9t~6l;+`{2}G;lJ_YgL)KyFKmSl*6i5RxDzin=CXxtF*b0OkSsF5{
7hg#)N_51yl8D2QR&6`JyrIu%*?$rA;1<R;X-PERj40=hv3|k(^CR0mPPXw2)PdQ{rl25Cw$`&t!NEeY7h+fJqkH*3l6c&^?OHcy
KnA_~NE)wYOz*My4YR<LoUqE-m!Pc2#kvdm1{s9#)zJQ5)oWU;EzNqjjW&(31Q>M*(p9ibzU-sUD_#BC$t?n3+9Oq4z;Jk$46d^J
$Rd@zD7np0ceCAGtCp`ejC9Hbn!#wdrb`F-dJRDgbFwK)m4-vj(^!h3M2Hk7cyjru$OJt1(PgO-c*FTX6+@mmjoI;!f&%G|!9uBg
&&2cLPT)yXpul3`2qy)uxL9<caAskOs;YU2?rqEXiT(MYeh;Qy--Ujwh!GXTAQ<F>K;tK64@7eTj(2Y1YUgKn?Z^x|`8q5=@E`M;
VZ~+yMRwhg;HLC(U=T7>H2HLY7qhI+C*M4dIgcdZLaB*(B{u0fR+*+GLmIn6@RKJsZgLDmNNT<|NP8zP+11xVCHRhMx7$2AdwFv+
!UzfHVXE5b;5NThXw?Y7ce9nR5<F)V+*;K{(=+ey%9-MFv2-b~mVQd=P*{32a|@yE3G-B#|3o5%`rg$dN{MpGk|H6Y!)y8GNeiwV
c2c~W`^Ua=pJRvPGF)PUD#LjD&UJZA?DVDJiXPeP!zOpo1y+j8zAbi7eGZ78k%bW#4pdXp*h|M02Fk}`E>~_-;?@whoW;~G#00SR
Tc0)rK5F%%5}{QoN(Awd4ROTmCq$Qi-2JHRnk>oggr@n50Unl~3aPe_7q2{qDOAg<&A>xV_Z{<+4(;T3mq=eBaF|yI|Gp=F|A_I0
7+oXW10d!W?lWL-ky$Xjtw#3u2hWVd>_#q@a!B@N&vAL75LVYgtNMB?n32&Z9|l#2ApVOZvsn6eF@b8%Z^r4=6r;xYWa={GFOAuI
%m-m#Ku(FrIGODLvAnG^Mit9jP$w`RjNa-z0ewvx*Gaco;wGpywNbs)wZDt$&aNP$tV|23C#4u6uxYPo;$g}E0E{8&dmR#Bv&3ZB
#!Hcz%wzyLDaTT6B2a`O-fH>u{<v<F)|3dT#_MaOGSe#cU<1K7xc@=4t?)>0&(LUT7SP`(Er#5f+Zq8#bp!&vE^~|YT{7#-#$LHi
fiSK{h8w{&M_P+3n!!4G9AZRyo5=rdQN2E9P&Y<>=KDZ1SS7S5S);-iu6f5$@mBwd<M7;>^r$-;J)!Ep&*Kc8s3VRHncwPr%AuhZ
Y9cO=o-1D;CZ?SEbz9ODtAXU_qdfq0rz9{f%_NG5hkMCxteZ-@=G*q?KK&+Alvj`_&RN>3-i4q#{{hB?C<J^Z<-|H5=v*-{5>GVV
eHf#}%FtGGla3)+_r(0aONy-XsAT7zO~ES_2ogOfO~Fm6W#x2kgXX{IVw0)M7a*%qcH4xAbaTZZv%~okPazTCuN<LtK3WkMw@blg
;<&qGKg2<Kd!?F%C#zqgF8t;pQOpv-iA%)3Sah2sv*LWoe`sU?q^$f8#&hB{F`}d0vxUq-i;nar78XH#jOfGg$c<^MBNC)?wAz|P
=PUJt7f9nE{FI6sS+2zOg>JX9!{5a1Cg;c!s|=0C62@@r`^+}eKwrFRSIKV`=-kQO>ddByy8YdsXgOdK71%l!15HEieN4Wo0g{xX
IZ6WLTHF{f76{E@)XDA!zr|y}rYp%Y|K`whOaUl@A4AUzfi0Nj2qTQ+^s?|jmOp(5NQwWhj1VeMnXPZ?{n6Pe|JbM<Rg<~v?aqV=
gz~!uGuj{nV;Q$_s`=*IUKdwkiPPh$owzgDzNY@xr0E!U|6Sx2cP#V$;N7AMle{kAA=Q3LwsCYJ0cz6VC36+W#b{Th(tEm#7X?&T
^A>`imbl(G22gxc;9Dg&DD463-vA%WSVHIaV3qgvbey%m+g{W9n6*9l_k^(DMLN$}j8P%og{`k8@?1;Z2HVQz54qDWC(o2z1myGv
Zrb;jBXx_NmdAcTx#`zXJ-n>`-bX6y#CQxAdK55fpz*LDtVxwT6r|Hro~F0r5UOmT{DM!;%&sWvnd}OzY`@}4I(V^Px!N?grWgRo
c*JS6ovUpFSPPP@pa?}QD$4W_Ezh7X4nD#RF?8C<o1rMwNIj%;I0v7>S<;X(&i+Bb)xcLo4v??a&2&RAUMzLhFy@IyJgiur9^UQp
ZgLr^sQZ+f&}<H!T6kH$U-*VCb`{=puO9ptzwYEE4gUtmNyl|S(}&U8qug}_FNz@bpEq;NJ4r1~KdXhZEhn~u-P0vWZ)*2;<L4;*
cXw4gu?XY~z)Hwy3BpjF>}wjy?MgwBcd&JiK0JEm8b1hsHLp-C6dWcn?Ga8VIdOS!O{*f~%&!NdfJWhltbvE(j944FS~N{Zm_ATm
5Pl=friEO5EF&s{UYC0$|Ld&M>BW)Q6J8n#<0DwMMIMtFO!(@Bl#+RNGYWgqYsN3Vrz4M`!Ou8$E%}(9)UH#*DL-Jbk&ip`eR+hq
af6H&*%afp&jjB4Wpwpj2A%B~%WBc>aH*^ko|7RyFp%MEk&NPi`Ah6N{VZi-{%zIB>S}3fUkwFvu1JUcx%(GAbI;B>sx;eWKXo&r
e2(`blVG+XMBc73vtmBUoJ9TUj5TL=5#tzckt4lRB@RKRS&v(d*_eXmyIcFT5$`$66bY#h<4ymN%P%_A<118@g4&VoQA-epbQNwZ
R%Gbz@<xejLfoLAS5<2s%fZl+K8qW2xZ=LEPIRNApx4=FyEkYwEI05ewNNr=c{G;t6ueAZolQcG9Vx!2^*R{PL-!W6spbxPF}C9@
8n^+)+*fRb{NY!1m1Y|QJ$t#~z2Wl=x_X0nn+9w^IOCbWqI94mp0;fPb1H0^G#z#rXw85ryjl4ietsfluwZ8XOCNi|kpb#~boR=;
TasSYQepBo8S|^5Jnf;opqNMQeRQAk2BmoGMAj5JIN}DKC9Ll!5V27E?Lc3RNhtI6c^Kh$a(q0PdNQY!PMz<$Y~oN?6)Yk<Kt%2a
Y8d?&X0k!>vfq=zvIgjLf^ITi6qhFYZtK|;y<*y`K#JzT_&&<ztidSUUuZ(zR>pUqtDrT=tWkSF7>)F@k8b?(STNmwtL<M)ySb4f
RqR%&MxjHh2mE^Bmmn=P*ZBe!{^OCp$9Ar%fPJ`qgpVE7NE5Rjbx&0i7Arbs%`S$tNo>e~4&sfk7F`1?EXrV1EgM_-7$E*P<c!iy
+TzWtwf>{!d6C<+4i16j)#BvX;lNmwoDj!+f8b;?d3vP;Ju4ZFgLfqw+~Jtw>WKjS&h7X*e}crq*Q!E!>-8Swq-+Nb5VsOd?{D8s
E-crUPG8L{v%BVsF#rdApcmTzB_sqM*!t!f+xdM!GWbYh@$S2T=zW?ectOL$6Or%pB@4<-T~%c-*318sU|Nyu+CLu)p`=DJ3>pPN
rFBopc%m7HY85>S@==~FE1b1I+Qk^%xYlcsQIc~GLh?yG85|tEjK5vvgq#RBCPogu*8`>Lz6Za%S0$;|OHS*9dE8iuM9K?nR1R`I
zUqj40;JS{B~(B-vLh1b#S4)iDGq}6<vMESnuD^h)L`Xh(9C7_ZOD5ycP&T!uJnvwgj8`2N%q|d4Sj)7hp-*IuEdG-B}Ln|dq~}v
vV3rfVXctAo<^>Q#>injp5YX@TTPdjrHUR5YbY!%Acn*QiNwm7gE2ozHT<*5@P<ijdb?J;!jQgPlOZeG2zIb;JC8~Zf{nBGwVnUP
3Z$7ZgV*x%4B-$Z6g<HA2lXE}+16BD?w8k#<3z7k;3>0#yR!rEeOE0~M&sY3lF5lTPOH&i6>$mZZz^dsAG8l9dL@JHm#kd!m=Dev
65GtqXVa52I9gRz!?&=M=58fdOAz6-NR2}*_%)VFv~RPI)$shD=V4dv0wLt+473(_xo&YP6DeU~SK3P*qIDHVu&lF|xu)z)xQEy7
4Bcs>+tg6#@I8DfWXiz-zc5a7Ozq!)h-0P-feYKpr&%f7CjCci>4?J4ws?YC9mhu-dssCRQ)BnD8gUWC!`G^xJW{lo$*yNW8P26}
O6`o+7OaYlJZU6bgx}D>eY_80ACEq-$++GSB`KBZ)=6EqiHVFzq5eQO0Z`8EoND!D^jRYdkwh&}a#Zu{R`Byy^e0rknLt*%0CqVX
t@g7ZB(vXD2pQe*2G!fc61{kO*yapz_eCqsaX$cDzIZ%u)KNk@8@rr<`Q-;Vn1_Mc*VK#1ir-I!`00zdrqKV|^UW-gn2x1*Y5mXv
Y>wf^#$iGn%j{+eym}qX^&YEvbr32<R52)<6G#M$c3-)_Bq{bcnmcazc>HS4RMbOL3T@WzJ~-rQx_Nq)ni15J!XqquTkd`JEWva?
ldz2$faOr>axL=!P!6lvEj_MaVw36DiAvicAd{Jw*ptE9)!HZ?o<z33v-H&KYY%Bto-jH%v@JsX5@`E!jR0aps$-3;!%&T5r^_{E
g&6Y@2~f8JrlCi=nGv{<fOJJ2zbQES?HTthGxr~#<o!8tinCvXbIV{Nohy+?a}=MuuA$;#GqH-W#+k0$qN8|v0KKB0-9TfQ=bfLy
*qh+DesLmS$8-QC^9?d;0zUAy9Z1RgdP+Cd88%xa=@SGb__qIs4Y3<HsAS~ABNLd=0_(7`c@0k~Mhe@n>`X6|37M#3%<QEPDUZq#
tSZKZ2XTciv-R2nxIh)F4@F=;WW6L5{y_7{T*~zgN5*ugiS@xhpqpaj?O~cyr1LV7Rd=(OL}mtmi$uQ2y#;CshQvXd2o9#nH-Pv{
o*fSNM#Dy;>KE*hu#EOB`ZOxtmieMcwVHpYtBCoA%%`NI?EHxNqQwx$mn*s#aKo19v@g91MrzRl97cgwpL1XuQL#23{#NM_!X4?#
4#C>w_yl=sxQ*g#fE&2B0l7vmmtcyci|5oaWTTtnBe#=dbn(ZTCVg13`opf=d2GVzlrp@4WUvjwVWAbEn))_q1B<!-PQ7)bs$-}p
n6>;lau>itwk;CW*RB_!|HW4j{3a9p;3Or+RUmnRj-*_XW_Ot_GIC!H-h2pMQb9R|QcX_HhopIm@|%wo%`{a3RpAqdV{8GR=u*2Y
+|AL#<)1&}nK*q&rrrzDPMlme8($~o_Th|7sqzl-4Ylfa#o>mYGQuU~Kq7ATUHD)I^%N%GdtSKMZBBqsIdP&hR|+M^L0w<Vs#rda
&B=8v?-Thyr$l-61cfxab$MF3fJe8iu^#9i2B-`eNH)j-N(xiW&Wmyd81bW5ok{YcEK#%nZ$9U<Vh@kQwF7Pg@Y*vW9-2%Le}V8h
@>Ggwz1#eZ+Kw4Z#I8S^qOhkAmD9`U_?h))=p0XNa;5`2PCPs`0@0$%vk2fN#Uem@`j#$Eho5OWHyxL&1prXr^I5?Xn`4l<?C1f_
w71VM(E`Fx?>A=9ZAUDO64JQ_FurJz4YS*t<KA<oh7Sf3g#a^7_(dgF?-A51<2v{2nIC#h#L+MU<W-6L!f|)wO#X1fIW3x#ZSz4K
HXbrTqeT5BMD;Cnd~#GQCezlMWrc+oR-n*h^$`ix!QVLvcmhwC)e9T6B2Ta3j`^wAjpd<_fIjtrFkm)4SwuV#8+kI`G8?lqFX$H<
3nKmsCZOrHg;~~PJnu&^Fm@7=Ngwc?@G?$x3X&a~=cR)L#}GEA8?I(662Sq~n<M)wSH+=-I)q;yT9e`~qpt<w5=e!*<=4k#>phvI
p%T{~HO94$IYV05CXRo;7Ewhy2E<<JFx<aIiE!dC$n{jnRi|C#xYnGf$1&FgFSpjW5|;UQO{Y)W&zRWic4grzR>C3Nh)%KBv{qiU
ILBr9oU=;4#58DD5M+6qz=E?x^Z5moC{*|jSnkO0#n~{aTUe?wlem}4D93f^&(x)t)8B}Rk6<hT?||s<ZvFYI0IK{y=d7eVXB%bA
x8~z5KZeCw0tA6ocZ8OOTLJ0M?{=HQdi1^)7-@7AgH8D}u~?e1(m@fT8Vvl<RQmirADnysYX{(0pjg?Hw$mP3NZ;Og)6s0Kw(Piu
A@GFvHt2b{s%HYPg5^?kSD;F?-2U5N+Jxso_uosY3(v>^g`=)GF<H6}{?aX_96DHg5yvOdU9~~%F5)zF6+FJRl)gf;ckR4iyt(DO
p=+bqh*sEpFqacflcDTg9z8bn_;uMMxnvqfrTRa({6$%&6z(zduEg_1_7I9a`G@i_WxcRD@mLWJ6=Ek>Wykk*@N^8(2f&2xy*SXL
<8C~6L=hYp-yv7`BNM`aOY=g*W7?hAb?2&E1{b!t%h#*EhOnKQ24pj2U-o!G!@uL|G}QAAaDtH@`$vOJmh4P(j8?E>$BeoLCL~WA
v&xC$<Z_$2kODW^@1tQ>Xka3R<t?NDg_{^YXRJaIS)Ge!7xp(jWJAS$GqF?V!oK}*F+kRZIP71S<4j+&Qea=x*j$Nnlb7xhlXT8a
^Bt{CaBy+t7602ZT_N)eWPC5XB=sYZ)?ZAFm$JK)vD4mjkk*EgYY+4?+CKp~$3e|=x!ywg(0}j2mA$5q&2!YIvWrTs5~ys~;fU9L
oLv!Z*Pg5>)2`6)rI%so1url}3N6JlLg1&WKpLgUFUW1*PKHd-+|`~xTC1ZG$l4|vIX$)ub0R(?0ifO8AB%GHXWx|;>iJAA2g8rS
D}74@>|a^j!!;D-D=`UD$C{kb`KbfGBg$2ZIOUr8dTTbq0CUSC>9{zziwqo7u}!$&j(Z+rz1p{(iuhZ*%u+5;sgJ{jSK=)CcxM1~
wIm1qlquMcb#!y;V0fVyJ_K&PakMY&(q4UiiTjJ|)6KqsTuQ3slWHN5JSQsF@cA-g3ng_4fEnvZ?or=88!i<;Qj<wXAJOH!a#Tq;
*mSCT{9w>)Mj*_?Jv2vFLcD=}30i}T0Z}Ycn9y}G-A2+D^Ka%NS^*viczmX0ckr^te}m=HSJvqjb&`CF{odl@lNw0UvB;FKq=Eiu
HI9b$MbHq0Ac$FF6#(`Y!{KYd*H}8A7?2sl1swJ|)^wYm60AO>gS9W-AFC&8myz8FF`>W2sxRxGX~6C##}>Rm9M;PGc0oULebsc|
5RIxh(DrXI3Y=j%&z_j2AcgUbkB_h7eFy=3`K+xe)~>|*!wtftlSr|>Mi`DtZ1Fj}qvZ4}^}48y$foBo$gD`qOSy!7(xuII^2}Sp
DINQ+1D_*!Kz4X4sQKh|1>f8)HZ7#7Ubh4;=`|VVt^pa8-ZZ2RvboujG_WV}oWZ!Jt0WRLiLSAZxCmb6IGt5ib#gu(qg|$2qH%dL
d^d!R=O+XuZL-r$M3l9TWkG`<Sa6lgJmyEST(T^JLuK4B&F2edjV@c%*qIlvWURA-A8Le7yEBPC@O`7cx4eUH;B-bf!jEk<a`n$Q
wE9=JdoXtWHs5$d_@7rdAKZ<5mgK?@g<e`Pm~2a!H9B=io71#JF@<^{IXh!6$b4}4tTmNRUUYdMD>DlVp#0$UwIg5!;0T%(U}yv3
-z@(`G*lC8qe$eSQb_hU9&(XwEQSYcU~A}C`A_Y|WxP4h<LpydVZnz)Rj_=lGeW*^#F=iFMX&?OefTcW!%<AjeEgYS+x>z3tp8<p
x#6Y8)TZN^cOoNukA8!T0%Ik+W3PUk8XKkGmoTSZ{h9>$VQyDCD(wW+)a0NIwc!z7Nq&BUt}68lvymgrs0iYtw*u(+lJ~q^=xSIe
j{9b>v6?#)^5TiRr@W1K#%IHaM#i*!%b^BH-oNI7d7O<<AnJM;MoJGgpg#A?I?3rTN?ey5@YRltdu`DMx<p|PVbjdj?59W;pcb74
vO&!UDfTn2(JsJjtzW<4x7-?pe44H%Rff9kpX!_WA~XQs(vM9MQ^%g6cWW2$xQ~XPpNCF&0LuPI%z<b1l%SyKc8(R-*%mG*y1r_S
1}L0vfb}sVmL)~j(`WX7Y^yo#%Bg#l{uhHJE-v-N3M#-3$Z<Zhb&ULKlX@CX^g%6qi+lz({;Gf+yILt>{kZ0;KE-4~7%h?nVHV({
&6S`^MqcEsGSm9gY$C6%<@M>^vidE{DQ()@@pfXKZ(-8AbI)0Sn3Y@T<sp7<?S!P>eRBElE=*<*_S-{VDtj3!l*z{j%oOZ_b9d(g
td)KTm-G>iCc%ASrk|fa2C|nx@S(=JqS`bstwei6|Fn_6=V$q5PRhGU1N4*1og5#5PJTTa!o7}jk;wc875ld!+iw-A&z)yTrdv_W
h*^?*jm3C)WbjbPj*uQ@=B2eSOe8Jgsl*`jbD_HO3ih?!WRa}Op<=N6`lZNgxheFG-7P=pL#?cpb7Xhb?DOY$9JpVH%9^fqwF#YV
623ZEpNpA2khI)`{p{VdN}TDm)|>}bz-x$qaxkUIEZsR`)li@DO$_j)pN5b8>Al4DIbrF6EMTSTU&4+7i8vg%Hc!!!Tq}-BbW+zP
jmHHVmy_vNeg)4?LpEUh-Jz5XKb$`!X)y%9jY6wUL?1<iWAu@9R*jTBjNwCwiqv0OpZM<Y1X%EX7~ozbVA$$cH<WQ%>;wLPD#=CF
FC1Zv`jeFsYTj7<oL<rii58KAXjh6G3i8Z`=OkOL4tL5Z2{|5UzBZN;q?-)L&PkHb=N3c0wb~Z$WN+RCKXK(&r?HWwV`1)Tyi<49
h3{kua)Z?tMH2n(s)s9FLGcd=Qj0`AfwH?>dx6`=vqvqL$KIs$+y*@#L))<<Xfp$yM3_PLRjXi}J?qnW1S?xQ$pX*3X8CI@?vX;!
gk5~G`qzh_n&4%Si1UI?QIzo^_3pPS?PXMf#62z#6Oby?vv*6*lQtr9Aj?9Sx;Il0CZpr%;LE2%CyA_Cz=Bb@GMATHGcpVa=*suy
B;LLCMq0L!>!F+!=0yn`gzl@IXuZ~y)zHBS`|?vslbkdFa`VNCFQj%!Q^Ez5*#^jM2CXHaUppXa4a)(>4zxnn(JQ~R>)}bRTz`U-
^=iwIgzuo82kNQb7Q+nWV5b0kf<a_yngxXF3f647y`NjqOdW3vMYq=-gp4?eXTtyR<I3Z!Qy2AhDgZmasF{h=svKKlk7njm5~Zx9
$<Mps><W2F`eK%(%yVw<o$CYiTo;n3mPru#-&)haV~~aqY{9)O^7Q$=HemSC_M|OKnD=AplBz?TtGC#CTwTmRu0Rv(@^x7&sm1KT
AvC92cS^yNJ)zujI8_i|7Cp@m%eiTcYb+`_m)yQDcH35@G=5PjSLVM?48F<R(n4sgc6>4nqLeX%R?Q8z*PBM*g4!lq+Qq;oWhJ_M
MY_~FzQS@LB3d7EMQK>VCkoX2<3Pldm9<=U6N^b9z@GM$_NHvkk23fGo`vE?aHcB=7SNeTCazU9ilU98SuJ_Yf?)X@IezyF$hvDF
QveVcW^l(EoG*g{s#D7If17Ww<dzZ;D+@!K&XZ3cV5b*0U;Osb+439E6UAR!btzI!G;RbF%{=T(PCL87wt=e~r}kc9Su<4&+{dP0
R}aKQLWkENYymFU^W>B6Iry*eDs8Rr;Q?^(rWtwtPm!gnoq{H|2)bU#i3Ty2VzO{7R+o*dMLeNxI##D4JwXd4Ag2}laINXX)ce&@
c^z52Jb8*V;MKXY5`G;RgMaP8I0g!#e<>r_#Dp>vkDbtwVLR2qe4Bepibel<%IkZ4G*@&~FA6F)7xE3!w-Rwozqf6$16&9*kGn>e
%sdSPQ(C{HCHCQNN)sg&_%Bk)@@$x=oUaQBJ9I8z)YwwJt2tSLLbp0^@3jW3(a335GO>#5$q@z(Bc?~0=Kg7^zXThH(-~<?%`epF
UeJ|pI5o5*ees&2?;9dgC6}3cJ0=<;cZ?J~MR0*lsZR1f>_mraj;|SP38REYQbNy)4F>+FG1yRX$_YlU`V5_Ig|iD?aswiebQ}jk
S8x{eZw#YUSFk%ES0F^d*LkClHb!_XGW=~<kt92SChd>iHZq*2#vJM%{aDLfKn#H+o!QSz+?8jh$*;r~I_cVqRO=KLqB&+ecxho~
&h2Las@?ZI>Akyre0t6<kkSd|sb^g4w3_Lb0q;W^YYeC0DsMGPI;$}KCKlZ^YUjleDYnX?+OE1BuGT8fZmt}VpMFbv4WnG!TRFm)
A*S>AsCD^&k`PoP{yB2eI3|x{vvpid*(-Y?j}kSZrv{||Ld0F^V)}4}@|_tWQ9dR%kV-IAc!hlgt-k<ue#sn_^6<(M)1EJq{<SfA
k{h<Jf?AV>sZ6Y8CyH&vPkFc4^-0lD)8Mn2dm>f<c{=PYb+1|$LRar$1&`8x5B+5MC7u(p@xuP8RGI{KYH68Ns)P@@#OJ(Ij7!)n
aJRWIEIAIgK#PpUD;6CvR25{*12djg!>7;%1w}v0(hUX0#tdf9<dx&Tz$#3%hl!q9dC_dH7H*}*^5>{^)^v5P?-vN0i4}nh&L0Pv
6hjFFy*Lu%rflg_Y!lXrS}o>EzYjSBHLa>kM}e5qV#ZnSTA1Z1+&8_gZwA?Xu{@UTQqJSlnglbdQ@%79s)G-FUt7|lEhK%Hh+m2c
XKXpg@PdI;3$?=>Q$mz|qifv*lM=dnG$Dc0DgYZf3H*o&k|uDuExcvHZtL}oqMkyUU>tP$yn!r{!cisIY0h3BGC+foY=+uq%B3En
4e2~Bu=6tfw{VXER+4J_*3NTPd9|t%?HPXtdQE3|cMWrG3FT$JpJ(@-9QXQUH`XB5&2Lnlj(sBEj?o51*gef>ucbp6mgUyJO#?I2
dC6!WdufD^Pm$q6)e+zpE0XkDLw9u{+<ob$N_F2zh@yQMrVBInwDSr5b05`}&9){JC&~7-S)7#A<w(I!y<a*<G8y;VcLKAc#!j=M
p$dtE!+hPF$jix;Z4<Y9Zw~}|s(wEZuO(y1mWwOA%`WYGQ_O*Ak);mfV=-ecpj!t;;f@e?br2BZ4znA9U?#BrFfk=FKPkQCP5`li
RO3YFq6|o5S=8*OGGgUTay&cw5z!Yj|28#tLqiNz>St$oZHb|k=ljQ0Zd@0HnNDNBJN1cy*|!npR5icpS*%wsc|W#CJ-jBtc&Z5Q
-DdBOSW4RHc&z3f@W+WH(*0X(Nk<+{;IZ8&maa`^##+%KrHSt;7q!}QFlHmfVyCHCOS!5%F`0P%#}BpFDGwCXx4%^|D<lfa(GWY*
N7!NA!(khKo52!}0hH^IhCGm&dIbLotVpQv*;Z<!6tgObJI#KPpvR{YnbzG+{7O`N^LRW}fR{i*VB5Axq!IKn6v&C*4{eASpN1CC
zEl1Y310Sv(QZ7AG=yTKqw}T{?kJ%2YO#CzmytXDs}-hxx{$1XmKIHrb2fB70HXj|Jcnv@6Tz2Axt1|LjZ#8<*bOz53e`Q{Mk6CD
0;YCBgpIEq9VaYm35VGLh~vIxtAEiP7I7S~`eaM*(gnX}coV<ua%+czmwknLmEb%vnsDI|P-{Lmr&J*Vc?*#WIT<jKfpV@@Ne=ze
`fsd_&V3vIvX|`bj^e!rZ|Fn+R(qn&vsbpxXeB@_*Su{FT!Cyw|G4s3vZ-XN%=3k1Y(JOyIZuKJ8fp<_r=NfdD3`kzaJb%Dct2G8
m)H^#!oQ*@^YLo@^5m2n9YkIy(T}E4F73lOL0C&)ji?ZR0>s7jjqZ=sqSNn^;5rt}37;2gaM^VLy*kSR5T$IY00H>N0)U*D0RR91
K#Mz^6c;-%0{{R300dcD
"""

# One-point GL(5,2) transports from Wu--Peng, Pass 1.
ORBIT_BLOB = b"""
{Wp48S^xk9=GL@E0stWa761SMbT8$j;s_h116=?BfIT`ZqERnKK%DE^@62`$KWTfC(A_j7M`;pWSvcG`8f(PI5vlY>Jfyms7ra78
ZH`FRlo^`tpTZPd`6INTi<elvK`qA>K;Z-iV^jEFrhmpmLvPT}#cYhZ_?*v>;?`$xCG`N0YXKG5K|f~!vc<pG*F$7<6q7Rm?URNQ
ouCH;GCMgk+eUC!05VRwQ1vTzrub~tL_9gk!>{h-OZgz`!C?9%86jJ5d_z}k0ZQ>P`R>Qe9cWA$cX&o0-c_-CXI!#{VzN=E;KHFG
B0$@lKy~yJEiNUbClpEXgU-m_>og52vi4hV@t}AL3V)*THOj#ClxU=F;z~!z#~rGA5k!p)LcHx)fNVpN=^(1R94`MeV2(hFi1PQ;
#_TIDE)Y@wZ8Z0`vf<w(ysRrX%)CwrEQFp2F#E&H+=+kfRsrKUH>MUzFE~fO@O@n}T*&~Dj_!L9y5L{Jtr`IU_jQO+91#U*6d-3K
ZpsevvG`;E#q!>ES>5+1Z^&vTOqgIa%cXD_`g78-E78MCf_{*_#P6Q{qo3SgV*vqRag^W=t~`BEq{%xoz9;o2Ko^{magy4r*Aa~)
$VO5BpI-|Zyag?LM7jn(N0UN0xML{SRP`@f+`E~V;1l5|K0)SNXv6Z21E(_fLuF{mXVe_g931jLRAXcT<0!oCc~ficZtJfSF59<%
Lap=~P!Nx#Or?e{ll`i<4FqZ`a^31=(FPcEs~Hw1?EBA$=d}<OA<$O99kViK;!aGAsue$Nk`iw5IzBC?72)6|jARZ&BO6pcfv=@{
^NMi%aH$A5U-u?lq%&s00;`&BVu3zS1yto3WfI`SscE0KPbja*ZNa;W=}wup9UTliEmlvie;6=4>G*_L`FrA)ftn^(DDRypSN2zJ
r|C}z4>a{yZK=Sll0iGm{1Dga4lN*Z6k#0DyQ}g)h<mwzMmD2NizWpZ0s!43j3w*Yn@Yptd$W9dMOisifWf-HFn+P!;Z?drofZn`
Ld>ard(~>pV5`VxyHa#OZ$$>$OX83c%|qen+#h?ND`_<9iH7!oIOYbGZakww9R(YY{zFr#EgJNE$MOrvC+ch~MINB=5oA!oG%(_O
$Kg;DPdgi+d9A^0h7V+4Z#aReo<agN-X4V81aA4+$NrD-CHG-@&i5nFy|v^xj~+SVwVG|ow92<=#FWjkf=(Q2;xBj5@L7{xd^=-s
Xd9}Dt;wHv1bATEP>A5~xj(9p5WVVL_w;=eE`%b;<hXZn(5AiX#&)L%BK=Iw7u6DHHQRo+s*VGQ(yq5^Az__&0{Ux@zX7XV?s8b9
-Jc0tOB-5-+t+S^^$kooBP_>v>maax&2YQ~u};<NUDf63csQeu6f(tJX^~eScdF^suNlUgO<S%D%Ca66PE=uhV)&16{>ZcyFN+J&
YiQwU!J%O!7yv0bTxIv82U3d1L;Gfteb8BYd?U%J6v@Dz2WllT1wGYLv)J6~1pK3^OQj&z&K^{qZes+fcaPRt_K2FE(WU4i1dQ9M
|Emfy$u(qh&&ZknYQqKHU$}MxuEI2>6}&gaRcf%dH(BeQQ069^l-eeY*nKzA9Y=U*nEkllKx4s7U|d$p^*^b(Ua5tpINwWHM@H5t
QZiPf8?!GyS*S_czrX;Ya8OK(UHub&x64TZ(JUfSyuN*dKF_nqO&OHNcWNk~(;$^-C2W6=Gv3PVWq<)=5KF5+JxiKL;gkvvu=7$3
R>4bE*()8f-$74<TRg`@!&`kW*~hC7LzxK-Scd7<7j|82fo5OTkleAP!jFJXn;3AN7I@RK9t+iVP-aP*3EA2cJVT}Nv2bwlBNfDb
lk)S$3gQu<&x+&#=gF5sdi_Y&NX)$FI$CD=XmariS|uMlr5-**$+JSX3lA@PInh%GZhz>L9ECNR`b%Ttds6GqZ=3HYT#g+K<}Z&N
KFba|b3Tu5FT-Ryf>SS6CiF9PEI!)YG`Dds34W~oFQ%kFGYLZo+fMj!Rj<b{D`kQ)TP6I?9OvanG~(YtznJY_y#?!FiA^{A%mC7K
^d68+nb*7H3H%|ai6-h#bN8MmJw`XL>Tg>Jdxt6x342c2$n4_Pii(vO-r7>od1G(3m+}=k%+)@1LH-M}C+V=JFXmf<fc3D65kWua
{{Ae84j@U7wX@B@S1sr>kzF-~(h~Lu{R9gpE6j5osJ)kWL-s#hS^B!b^ui^6hiCNB>Yw~KIK5WcH}zCeT6le!1}Qs<uNh+!1=H?>
LSJM7;zdOtYor#v5uUq6{A&dJ<kw_7=nvn$)g-X~3vk};Xau@gNMDm2JftO4X6r#oN8-tY97no{C1A?LX?8SoLHV47yNL>DqVtQ@
g$c9dLXrBP)&^>@fFMF{f1CBEmA~-W>qHMfd<|;smO5xg_3LREj}A_1<k*3BcI&}F)#eqFd1sT1Z;LDBK&Hi;3dzX_l~9XFwS0h?
4aoh_q&qTGbqlh|0U%9VBNKAfd<b+C`~~uL48Ib#>Z~~j4}GR&YP7w~qK-aj7n6w#>}%@CBzq;#&=e^;EPN($V!SYI+J-(7fTS<Q
FuZ^<w`eKja%nd8<*zj@qR*Ltm`cXWfbp8-4W}U_dUv`R9l~K<*t5iww15L)Is1(-!%%vZ>WdpgstH<T`RPaeoe~Ujm{hiydNjGk
+80hkKA6xcQP&v1OY_#feMN@!hsf5?i|2UpI|J@Ar1M&Hl~aDV@$rHUgoc|wmTToBk3>-VP>!tz-AwFOfPWCaC^qoGk7$+eXZR%5
5&m^cv}tureM^cR=@Ns~V(xugr3JY@tVDkYl2RgTz07@_JZLWa`nI{hesVr~B8`v_w6Z#PP13VxC&D~HThBVt%)!`lfR4bEj%g`5
@DOY9@q4C~i>6?8y?BD*k(ib)NWJ4C;*Oa}^R#Y~p12)iPn9&~T6+M#W4x|k^*@ll+C}>7NXvy)U12)5cd0NN?O+YjDNQ*DK-t1;
ll4Ygy~!01Z|ZaHM^Dw9pqFD@WxWRC3=1cV9G&G9oapQ4x!?PKv~%J)t>S7*LPOwyiz@k_#H%tFlji#Br!p#@WU^1joh|o&hQrG#
wRKSBhp8Nr=Rum^V4^XMExjD<>&|H(Q^B-ATBHqg8+uQ`k1epAx_0oNJ^^azU+JSYgYduO;O^6RkfRR`6ROQVET~~TAUnROBxuQm
N@D!5bA9`aY_9tj>~b4LV-$BwTEAsgk>UG3wD{x0elr3KOUr#3^QL%9VWSYNW@0dYsEI7#q5>{56k?xPMy`2JfI}hKK@jNH|412c
_#fx#o!XG^TCJ9yg19d(*(b5z2@Sp3Pcf(C7deL5Sm?Rx-U2Qr6bFA*ZmYn*bvc?irLQGGwq}qbco^z)7=vcz3cwuucJeLr;zpko
6Wv)D`soOQbN80rz+Ar?`*J*d0yl9?D34}m7J>y?q*PEVw1TE;B`AANoV1`OoA1+)^+H9wlPRkMrByq2<<R!9<KYkdC6bl*_}IiZ
S#!3tnCvVD#-MEO*gZzK-JZ=!e8rY9Br45Ik-du(YEgcEyb7ErN|XT_yvG9X17}*XHU|13s)m^Fi>k0F;38aT8pv7?y)V-XAs83C
1($P7i!s5Z-YpE^>15L}&`E5Oq1IYh@FfyYL{bTIT+uL)6gs9#I}@_UQh<s9lw9sQN{{G^i+=#O%kS%WBtFl1F@|u3Z{mlV;Ot$5
qnlkK{%_D5cfocj9f#)^dZE5HdfMJ4tPYUImW|$AXr;{#HCWRnKVA74RBw^t;uOsHcI%a|<W=q|t;Hf*+-Y4v30_YXsC|B=GL1hg
Z>w-|gN9Qdt4s29w{=`sQ&p+<E(LXzs=Bf?wldz?wKV<}!2aTueXIyl{xrfLSmC>1MV;7$Em3xuw&|#NgBy4szKKlR%q)N!Xj&Jq
51BoJQ{jeopf}JJMt9(qiRIby;XM1L_^GMjf-{!i-F?9{wrs!p2|cEg(ompC27x(bjAFs}O<7iZD*O@1q-=d;-9vLy89xD)?{wTv
l8x6hMji`KUacsY+$;Vlv6F65ne%bvRh+zJJJ)A2ltC?Y?0jX+z7yOcwVc#sS@hobm`Pz8zWL|6^FyF*VBRSdXf{7F4<j(gc}P@J
MOo=vR=Q!SRuKJ@1IYjA7z~U8QM3I@YTeEndv}ohUgK242~mr9lrU6+w2mVDrd`&@PeyOcK5H6f7}9s6YGEES35*wu#D%t$f}%D@
QCnOZQ;C3%ZfKkEO&f_~ncSeh)<<e&78I!-dwsAHg>v3-A*>_VE(!S9Hm9>aoMFv7zm|yG&6z2j*Q+>3zC)B9HAu!)+~eDFyR{TK
Sn(dR^E>9zX}f*#?47hVV3f~k;@Fhqb2F)h)d>>6o-VfZ!GsR5kQO=8If#o`nW8f#W^bYoK^m`hxK9dNz<^VBs2a^WFk7)rmiI2L
@@F2Qqza;HLGD}WJ)_KtR~gDZSkD5QkLPD6zVX-^0R7Q$k)A}tI?Nu^UcqI*_U7C<SAuW2u33e9yLjq)|MlP%Je^?!ry^(_M9{CE
4eNXr@}p9{O@r6J^oOCzu^ueR;v`Kk^PsODqaw(RItrzS<jTTj0{=k-6UR>^JFcdA&*P!bm#iJPr>K>0Njl0h8JpD$qZXXv<$fU?
98CSKFhwqdTKbl@Tp5&3aHdNV{Bil~WUf<a)y|qr&CK%_ILYI#Gpk``k}{D_ax)f+H04B8e`U~$uny^HJZRGy0x)J4L92aBbM!W$
oAMB;#z4KdK5d3^ms*{e;IJ7c8qmL@gN4Cml{thnL%E7yw?dr&8q)-5Atg^Kh@;)TG9;==%>{+xe6_Lh<oEf-4^OL;4`~?EGGT!!
Lt7Caom~XaTgN^9{iP4zr2l5pRgi`~bbD?1K-6AjC)~1=Leh<zF2g;Vigb8DrUvYM%~8-@(jkJ#DVUDWKN1P$A(w|0DpCoe5|cr4
*)%`?d}uwW{_i|^Bw2rPgA1^_UpKt484pu^Ex?J#6~+S}N-$}1p<IRFoxZy&=0Kd=bW~CMQN01_Hj6WtV>2CLr<W!}?B=1+sQqPH
_$0Bc+9)gv#@I1!no<H>lB}emDSMzxFhbu^%jadDO02?86}KDWQu~ZKS*><IbPN0{HasRj)O9Ww{q%x905<2xtFegNj;4S&f)RoI
c?il`RlJ<*8`WY&34_9}%&46a$&D<d^9RISL<*jY122BC_Rsy{m&e3i49YXfkm}Ixi}g;D5G<Xh`7(wl?l?H25xnGIrXs6yM)gs(
D`$VG|Mr#maGOqm`&KP92poAhG5fO0**MwGOU$9A0~XZIn|X*2*!QR_se6(bweMMNU(+?G&_&PGeWmpr7N98Q&ooF=;~SxQyKDiR
TWu1U&tJDIjc@Ua7XLT}+RM`Y5&2<}`kB3_1#k^4D=6C;9$T(le>*8TwvVXFZ6i@%!j~3B67lg17T=x{Q6cU??#vE<fWeo#^BemR
qOGY)n--Rx9~hWh2!6X;E_wUCb8^YX)cNqYqalOoM>HmmF1P3icR<^W3^e?Uu^+;A#W-XKjh1Xx<C7-9F7cAnXny$XDX052M<(EB
dk$dCKijkTFLFqYmc7__8F#cQu3<fsFInC?fE)w1N6(0?8*UU8&%T00Lt&`s8s%<}nHtt;7aV~!B{1#avD1G=CVgBqt1$M^BR=|O
fC0xk_bo4G&vl9#cE=<1P>R>{QKKaF>Rf}?3eBbyU&>NPYIjEH^fW{O(<lW}wXvWXsy_4b?9RO+v5Bfa1^C4+y*_|>9<oCQrtYP?
D-}r)5zt<<i^sj60ZkY{KHzd-$x<0VFf}%n*+~XFf>cEr`+Mrc;ZQZLVVSc<3o@dPeJPj++iQnqbsTlyZ41}*5j3;Otq_zS2->Pz
f4Wt2ui8MF%LwHtca7ThhFs#=1|aXFu;7!S>vu{wk6EiR*`}_WB-@ruTpHf5rKG{1eN4nYQlF_E;W@&Hq*f%t-;}jjlOJDNMh2fQ
72_yeWHPi3Nnzg;I}&ka$rxpLG5TbJbqi&GBfAaB#R%4LNPWdRrZj1vPuk>!jiTzP&H2GW7L-lEnXmw|!nl^+hr4HCb}1vHVx$?r
R7IY&yie9!$VanrY_(-RB4QS)s*l%srAJ+|W6NrNa`5DZt1U9AnHjTga8HWPN>9E1^a=pyQMFeN0U!<rR>k}O4<pT9i%r*8P<~7d
NuayP8OEKW{S^;`2HgU`!!4Sd7yYcZ<ups`-ECyqoZu$LwZMhamXgXA^1RV<?_*HdpmV6sSAos08i69|V3!`$g11`gU4#YWE2dND
v2{}unD_tm<I<BkcYZL|)NTZnX@ZGT;Be9D>uky??o#{CJ$`CiDz4f#h2BS>zOlw|j$_%#wug=k7)iEs1nJ<-<>4Op;>eD5My_U|
ax9@WOOkcrO05s)*MIF6*jDL7Yf{5k!ApF62zF_#rj;&B#Q*N9DHec_qyx}M2xPfNgZWwzKMHroe8l6~0wS*+RmG~47q|%VKF*(w
xXx%OjfCqpXjo2kh^j@jt=7V<sy?_4+pE;9DW7|BR?`+<4xy~m?rnIB#<bQEfb9p!ASc5rC$GNXtXkXh!=U6GY=xjf#T$2h%L;Ks
f4F5U=7g_)gz#39`&$CCO0HPwEfv-*)$4p|y~DZV^A~OggD^WM^K1!JhZ3p)w@U{v;JOxfIuly;{O4=h?C|(&x};W^uSIN`jQEJ;
+r51YV~AGcT1iPPv0HE~|G)+yo^|!E2djCvHj$U@({L-dBPg1S;}0>Ov!L!p69P=H&N=qxCAAhPD!$&J2(c38M@J`@HTM1KSjI&t
iMC@)-@Q*uY{I`96iWF(hhG_P8rPB^k&ts=9)aNXguV%M-CgGOnG^@QZz{Vy)LD{ohFb<ffjgdCi0o&G8z>6w&6}%i@zNl2P&1?z
hmH`!f_`eF{fSCZE!YPz-r`-Gcl0{1?E~usNw0P7Fy8CL#T@Aq!d~N(31hl9ODh1Q6LOJ2gO4L8%<@~)VNG=h0g*9XOY=5IJKP%-
DVAmMJ!(?KbJ9XS95AO)Ze&^=CgzEIm6WX<j{BtvXmL++v%pj}=+jd6Dx6#OxyElK>&AZ4Yfk%R?o%xEUaf^hr&!dr7(K6*D9$oH
t${WHh(LGrVcJ6%H(v_X8;4%@_pO~%%JPdKwIJPfk#>Mdt-Y6&w?J5{-9DN{LUJK|ecv-C6L)K99;jBWfC(p7n#43hbf?mfqFpQE
1l`K-oa)dGs2$~e){V@xHnVartvrU{yi*)z2XyV%Vy6^UZ{PyJgu{GPo$6L%IeCSEHgHwnXQ5=nLEEALX@0aw!VWPkSuZpTa$gIE
mTm6eyPQrW)cL3Ld!@DNxmVs#f^a!!v`6@mo2L$B5Cn`EE?K`2Ql?2;^<^Q!h{FU(qU#uaA;}q*g<6t-#jPvtZje@A0$cMPHy=OU
alc!Az~{#y&es$nx}0KW&{H;jgACr$Ne>gYch*~huSS9O%zO1jZfKxts>$e2X}#O+vG1YdUZW!s_Cd!hX{dy{jy+N}e=V5{)^j%I
H+1cwt@5O6#lFbWd6fk+5l<uD>NpArPbat6=NvI8-ovQ#P@AuOKhXlwAUvfnDnHG+1(FT~KcsxIwrfT*2YoX98|)p1x*j0wwigPC
S1#UWz~9Zd3-GK8sEKVx$U;NY#-o);1RycH7AZt=?v9$JB+EuHXegs53fKv=>BK3bn2MM&50QMZCbk;O4P3S}<l>nYG&=t&r7U{h
n+w<!yRiLffKT|=JSK%rJ|omx0@+rrn+?ks=S)up-bBA_iGDlgvt5BXi*z>2Ln;gP751dGXiz;x@fq6RRbLNM7ZsJhMxDIHWNX!l
QtojS^21L5{q}D<XE<Phj3DXmZQ5bBa;%ldx~vBVuBI5rj|&|j+P1Q%UaE}7HQ+MNGPXK83YUfWuy~!)Q9LFm(3x}q4Z=7k?2F>L
G;d+YP4K3e^h=(xCI~yMz`o#NRZrQVwgrN`QoH<M#x{M%#fK&~bTOp$3vpN`M06pUTSG2^mAF1kcQ^7a#A{3}?TDi7`0&R!C=a5r
63>fW&swbx#kSwWpn;+NwByAzV3I`8I=;GSYf*F5?s2geeGgvWoUAF?Ni9*iU(PxVbc51b&~$p1ZE*pN3DdYFz0lEDb=LgNfgKG2
iZ}cbg(P$vJh!Wv1mf3cmK&lM`eB|G-SUv%%{#AN7OFc0MI@pu^`NmZRLv{dt|`tC#q%fYwyj;roh<Nk*zn*XN>y*<_VAsBrNzoI
ei%$JV9Qb)Myk546pu%-@@vK;pyZCMmvlWvxP}wm|6hC$B>Yi~5w`>XBSTTm67tW?fta@Zyagofs07tqrzN;_cow(`P`k*C)U0fX
#E^EZ`hU8aENo!>w<&==4&*(4S>w4DSc3@xC{ipuAm^KDnrHIgdzGxT0h>H((d1`b6S6Je@vonm@6Ryp3o{dtm@Bct3wdkmg>rFL
%H&@=<Rp}*qPNS(f8=Dl_ne%Af#ABICdJG<(loZlU7~~#I}2R&2Ut73OQV<Vk<TtY05_wk;<tZ4pghe$<{q*?7A)$YG6|USo1tg_
YmVK2gn^=a|LsGf5PHj`_&0icCZ)Ewh+(;G2+7yn+@eh$w9qmtJ@3mCSqYtN@pM35wxpc`VA-!7Tg;#;%Prv$^~oTDfTfTY@ia1B
zP`zA4ZjO7%tQPW2}hKc7#T8Rpb~ofeqh_m<K6kz%={clJ-r55qhcRRuCsVCg`>prz;EEN0Jhkzb7jc;@fi!k+_Js7QL*pUMkwNN
v(aYo@G$4kB_kzH+(R=%!AxSw(u&KgPe@JCB1`FD;a{7{9a&m2Wr!x`%%U-vHHMr-qj@l@bHkc%10>)o6bA&2B?EBx9s%dvtOwb|
S8&`S&cJ682`}RrOZQesX3wSSf<sol3h6)+tm+g|yK_#W_BFI$dX2p6v^iap27n8+b1h&;GiY&r)J%}6=O$H=L8Sdg@zM&#LDIyE
#l_3shjg(DzUA~dl2PehNo&w1;YYpW+m~Q^UJ^64A$zl9mL_4ahZzz)Ay0hL<fR$Vv1{|QK9o$R6soFPGAiKf>|pp40V(Z@ug4KL
HqS_^HpUeTcwr<P`B@mod&8vXuQ&>-V{J4E-K~}LA#{>7KkN|1){sEV4pjN%Co~clt_29$DjV91%KE-ayx<UQvNwHJ@aw&v4O#o|
35JXsC_G8ZEapO80v6nl+=cdadj7oe5GNmdxt%mSb(j%4Fnbm8;04PCVGt#ottb^kP46-@@XV}9pQ<ZyAdOJ}a%Yy{Xh^Y3gyKk^
8BG`k&o2xDffO+d@)Kf0csb5v%34etHnH^>7NzHH&3dZC{^WyevieE0FM)7}Z_fS1jk(tSm9GZoKsX_J7AP&0_>3iuoKNXsu3lSt
HR(A)rADsr3m|tu?=%IFMeknZ!C}F}q<$^s!6ArITv5IPNBdv`OKU}4q@+shW~&1xk-s664&-WI+i|u0+^sMFa6$sVCxk6td4!9-
0Okc#ZD?1l7gW1K-3RqJsR+8dNS_49A1RuSm;h6i&zb$?$?~EPN6Rhf+<J1~aZf%{2%>A_?0<I$5^|I>J|qeGPbZB*0Wgan@FS0V
2$H)n`4Gs>jB#t+fUnrS0ey>BcTM1$TY$Q>I!8Po6)u}pIBpHxRoRF6N;bSX-y8s#xOt;w#0RHMq0c}X@6q=vV+lqCMBdN<vDK9w
7L`SWRElzsu=|cz2|sYfwA9nbn~ikFvf>{pTg;j>b6ReFZ*{J~;25(QbkLFv3)bXGDID?fwm9({3)W9JnC2ULt>F2hAiRg5R*dTu
eY#5a+UeGzIk!z-`|ZFc!#f-+)ocaEP_ASfVUdy^YXbTn;NwjUC>C5i?sFDzhFmWAr>Cd=AusJ2!+`FO<$sA>sddw4jB46uyQjLk
FvK16E&1UD1lfqA6DPg5>M(>;#k$k}(0{VuN)38t6it`;jEtjFUdEr?6ow7J&mi?Hf!RHR{Hsl;j6F6A@5#y^UzBWM2ueP|U5hwU
+MlF<s6>P5>SGd0-Rw)9jrnKx{JR^K3h=+I@*b(t6bCJt<p)2uFeeW$_>gE;8A%{T+32UEK21&&Tv~_UZ97_UaVf_Z3hc+|qiK__
@xXC4m+EIiElp;@9An^+foy!G$!)SjhdRPB_T+94q-{L<(K36Fd$bhM=9^N7gC5+LTU}oucIHBW^uVxivGVX5uHXf`6XyK57ozKb
)5JlG7BAzeNB`kCqKz;Z(`g#sV<5IpqB1Lvh#QI?<=AVD+#Q0SxqU|=$1eivnV1k=1&YQ)C>V2FjJ(I6HhQDoyxv%Bp`d5GgVFPD
NP#dCA<$q|bUkoDE`;x)N1}PK5Q8g71g}yJ&+Z{X9lwYkeO0AM%VXK`s`czOVLr>EA=H7T-fWbEugJ&)A~g7!&%j($j%_!g9+Z}W
f;cga4D#jSU-X;lK3HZV(zjO<w_w6!`}#rEb1L6%GL)C6mIjAISh7kJ<(kVdp3&02HRMVCDV|-w=#<!5pLKBt99a_mIs6e*m4*+6
=1w%5gPyz&NGGNYy_zjx#rosk;Y*3i%QU5W3@7z%OE1i1%L<6FIka5*9B-A=m_h^IZ11L8YJ2HG=;c|>v{%gPLFxz=HGOY-RuNI`
HYCfXV<5Adgxb}M2vO;U*U%X^F-qcG_*QT(<BdL8h=E)v1<=Kn$I3Buf%Am(eJ_&({G>QX+*D|)Zl2#y_5+*1`H3iN_bC5znSQ=R
mgi%><FTciBdOnCn><mX;pKKFKG?NxRPbpMv^I^zzod%<hnNbb7YK;}iN}QDAwt+b%#gFi-9B-?VuDx7;AJI7Xdv(WHq?3*YJ$G%
A}H_<Q=fEoN(Mw=W2@p)E^Hz8qDYXL@R}yB8xMvs>%<BVAsv^9Z}+({JL(db)8h!@hsVUL7Y5k9_dgo`^RJ&RO`e-BN}2Ub19~2j
^i*Yl+tVuY(MzO)x1?YDX;f<HUEb|i7DW#YYVKO#Ng?D1Rq-k9%L}nYOb_>qr>INbXIFRbe1FdiV$m1Sg(zpK?g~CwTZ0^zTzytY
AmasCLC_azj;OHaN&;d80r^!?j)TV?7q|GUde_<ZJDAz?(u~C79ZHXPsOQ^#IZDBv3xyesUOdYJwas9Pwz^qvd)XD{jX`A#mQEni
7+#^Kw<&^p!RGFKjQ1rb;d}@c#m;xTQVdLgq^%GzD4tD%=k~1NM5T3u1#w~G?%ToozmO^BH!Ss=&@V6W%B)WW`sGyw?~bN)v0J0`
`ILL=oz3qEj!X@I>|wb)o1A1mrUW_z58{nY67}^N5zO@{$*y)R;>$fMpYo0qh}praN)q)bWZ|e-Au^)y`>9zt`I2DRk^+Z(glS53
*ZmX;WTSR`U^!@(!OCB{aPo}%FPBI3M#C7+b$)JYp7-XDc$Z2*H+JP~t#j~*JAv4py<8O8?$(%Gn(a^f(X7~Gy}4=S@&olxx7Mba
A2=ibH+wf{<4r|yy{;byzp;VT<kO8T^_3eyCa%RB<p2!rpc%3*u^L;*C9g^Pbawm!okn+GsB(A|_w1qPfl=D)`mWuqkpHzN4rD^D
oq?FmQ2p>}kcy`3L;9{RBbsVdsKW7DbrXVA(t>>%D>375J-5Ukl>92?DK=h@K`ySdToCtG$%8A6)I542G^4z$P>)7O@}mrbOl;_1
^OSK+>;&Q~F*5GGilEw-$HjqvvPeciHZxVVn}I(%JnX}$Sv<QJpvJFWMA0<>co4Ga<oKY&g18CSI%p#{t~J*1w+n3qWK$9LbTHyb
FrxN1mgf|kemGC($Ur2SYt+bZ_HoVM05M)8xt=N#OBqlVEXZ75{<%GPIcvUieK{m={?oqZ;M4;j#kN?SCy3&NI3>HbDOV13EZUzM
p+|=g1}7xTAaf?91Vx#5ywS@JKg}rWmyvUX!KYSXn~%$W_+p3M{as0B@ks4I9LF$9k>x%Q>Mb3y53VSkAX;;D+O98QJC<>qeoKHa
;{)^92`K;NWC5}cfi-_=-6FyB5F{Gf-B*}I21MbTJsoEd!1#Mjd1Y)gki(4|NH+xL{<>KpV~=28F7fSvZtz;y_NL+?-^0k({R;!3
ZFqKcd^Md%cD1nOfGLYc2&t)T0AD1~#<g+RGZE$;ux!THC~)cf7DF~Jmv_-H7Y-M@*`Ukt=55gT`C4G>x#ap-kW%BLU7WB|dx)J$
<6kEenO^ApkY=xMDmlZ}{~iYZIQSlRr8TXs$sXw*Iicxnp@vSBMk+-ybZAsRHs0H&Afh-G`<PwBq!-W!7NFN4`pX`217CrZ?(q@H
6Iu{HoV*v;eB`a_o-dy^2z|^pToB(Avm`smrz1-w>e>$xtn6z-b8U|xkBL3~%87q}=?%hZj~9u-_!rH&q?Msw9K_2%1hh+OO%in#
gZ4NDSOI?BRJ~KYPTw$Ewg*)}mT2wu>Mv?fEsu{cLr}fYT}wxUpscOWlz6T}KR=l3JxdMl5%&~4)Zmdmu%d5yF;9FXfj~>iInTIF
9p}h#`}mUI;)=PBLD%)znN%Tuq6X%X`l}p<1clC7gQMwS4xJGo;Ze{!^fj&Av7c;Bl5{Bb{jFdq`!f7h>=q(GqSJcb+c;SKPk+q6
KF5EgmcDM5zh_3Ff|?Bsu>m+kGh!>T;{3cenXxzU!=(3Y96#gr)k0YRf|HSHfbVTHGPe)4{&`=SCSJrf13iJp8H!IGIIcI5+X#=^
lhF$mHctJHi0Cr$bW5E6{XA7OhZ$24uzU8nW;#TneZYPZKEWqkj~R-dcEBf$=ZrR;;f-L>jJl<l#4dy}=wcKQ0d-q?`9{xGkqdoj
y}R|XR8VQB;q<U=Z%`Ig#WzR~TRW;A?9QNd&o?zYr_O=8o+Ns%mEk3&3W-Yxl%$3`xZ%~I)-{L|>FcvS^B&Biwnrr*eb-1EY7`>$
t8HS+kgX>2^q@JhHnVTHZbTBq!HHwaxO(;|->P9FuHV#KBtPCgIc(n4=6Ih-wt$kLM?*JoYcLQL|7?~r4Js~Os5dF66WbSlscdP|
s*ou-2O*vLrF(NgdspKjIjFOmGRkupjeRn9S2LN;=B=8~|C9o174x_RKT+w<NsFZpDI;ggQcANVcJMWjD(i+`&G$w(Qb$$hQG4D`
8GTgmLwbBk`8ebg)l;4)$^Gy!7|=7O=xJVy+ky3##eE6VbU^81n5oP$cLJXiJdRBuaGewr`4|`-d9C8Z^i*Q#^#cbPF_adsYFAUn
g5-(R)zox+0T7o=ko9!sOjoK%1%4R!XB{ndo_4Kk$dkeP!Q9ZDH-7RRNJ_OPZ84jfj?3PPG4D25fcP$ixuX-0iPRv0qJQf^3l9<B
HYLPRi{X+R15X<u9lz#;Y7E~lcneyf*)o%YG&a$OHO*a}&D}U52HbWbZa^?()yWv(oJa<e@iDc1&)lX=Ni*+PuDb_f4oN(CUtOu{
HkW(2m@TRjxnC9bIA9H9Seghf`(91z&j`ZGIO1OKHdp{sUvQ0NbHVqw?^)3DUyeGPd2L<&Ef71rCw3^8eBi+B8gBrqfYyoooD4%A
Irz(htp5%=+v{oFrv$tGD`V$j4-jTCjABE@6~#oB(j^W=tnjlLB7ScY*49ByF?XKh<Z{2EJ#8W^-u|-z;DudPp3STKiU5+AHrWv(
4R*RB4o25V)l#cj_<81Kc~MOkY1%K*GmFj%KFY-1+QO^1SBE+w?c}=dOPPD%4nBbdB5N(boB!}GE{?7)DIpryK%DsYNN}UKu{<Nj
2HUnTJ$z<igvk_eOKfm>>=63rn_^_n*Wt8d1C~(?FZ7%e`8L{ea|0nIl#9eB5*Ce^Q86?o;Vo*vmjGc&r-=-1wm5yu|KctuA!{4r
*kgj~G2O)-NUovRllf@oj}`-P@HHan(~0x7j*Gt5(o>qtq$##;j33vuk8puK6`l_ED=Xz9i)uIwgYqU)y6)VVbol-NX*R$XwsX$2
3EgmUDYIN_nqB1t)Uyv7Bf&9U(IWjQamb-mppR8e5v{`~+Wq+%F^S4=rLxCD6Ca;9D3K2Ps!ATZ`#sGZ*wO;Q4Alhb%`|OHcVGPz
nTT`jAS*8LyeS*sn1MiaY{$og!QU<@JGY`%c(9XKi(gk3o%C>z{+H@sZL<mF(%smz^O~KforE32loIi8e~3XCEURiou0Uzs=zA?Z
+=rsN)U-*j9(W;Lw)1%3CuhwX)X96)oCuv8*p-{<X9z-T3XjS(=Qe~2Ylh91BQv(X4n4tBN9n9p%jT_DlW>zd=<y!Fe99jJ`jIWv
qef@=t`)uDjsu@irck)M(vMvx-hX_KoB8uv1`b@zARw-AG&8s^#AS?pDLt8UwU3MkfkAWm94pK$So67^wBl-G@oYBiC`D=MqzR-F
A1meAkts+CcB2)#FMK+DIcin#dfuqWgVbA3l2w+(K?=(U=dh`jf4r>5j&jr&{(vpk15@yH1Pi=0jj8!R3b|wP1r2F`Umjy!hpNM7
8o157hCb-yFvF1TNYc+ppR}l`A3ey~?quC!OqhaUftLOvS1|zlQ&H9t^*u{iJte-<J=vY&g=CuX+z_>{(EMvcQEqvhU>dO)oCK$y
7Z6FWnD4AHh21`$iT!G%yWv9|F_E4%4nObML`Ay-oW#b?3w(up4c(m4&P*}Y<bv*XZO^`F;J@d$>tZr;*`h8<b_+m-e_LnSf9Y>`
GjsyiIXdXqS;*LzSMzbN>=4G`EDsPLrI}FJfpj3BC0v6yma|UCw3{GeEkLc^<)&3877$+QTPD?X7VP)ve5E!I44W4I7Ya*O?Jj!#
*4{_m2eN*#ZIZ*6U!b|4M6rn-eB|!u>IyV?(8&PxZ!#%vTb8X$lGN?#Mfvo8&~=vdwu@J^>_9rWA~C{ohettjb9S54LuP^}s)O_=
u_=#Y-I($Iju+dbHmbX0I$xcvU3sJcWdKQXOhC!$+ZxkT$*=r5S_Q43jh*B)GrM02RG$kL!5?Vfn&uk}Z~8-qzRCwXXc#963}vdQ
+=*av9!x`36B>DoR*mm~hf80uF`5<9mWMmno@EV^0i%))F!X==#@VJU&;h%Q6$t#hY<Ui4Ze8nyuS;B*2#Y7sdafITO9s5(S5$)=
my|@A(T{QlzrSqzVVmf;ubj09xd&A=S`p|VH!V7eA7E8yGL8o~k6Nf-I*io({8nPQxGF(e|GJhv#~nTgFHxQ|gYX!AE5p__xtDbh
gL44V>%Vmk1y;D0B3YeZZ%8oL#T(O_7pN+)U&=CEDY5o{ZT(h*b??iHiZRV!A^3^q{yfZGKP#dcys_e#K~p*{96Ys}snC0Row0oK
m*wtb;8|B!EtgZ7g5D3zO4O7Z=&b8@dfCXfI@pFDjZm{-=K_HEaZy|fpK7ri1*>BMvn@IZ>y=E3tkEB`n(TYe&1}^Ojfh%_qvY#-
{w}1MMrcGY<(JsnVG)5+7fCiT;#Zh{FgCK_tdN;TQFNH)FgdDsl``O7ff;{biP2(LWHT>+;~`<Lw+%&uQ8cH-%w42GT84*T?-l2q
*rR|uZZVc+`3Znc{-rssM&!SmCUydD!zg{8!8!s0w?Kq6+5fY+F?9EI>%8CtHfn)kq3@V!w6MhSFRW84`2U5AqEoi8v?_bWIhUL!
R9o7`GVmd7o3J+zQfRBpG4Qs0(C<%9GpnVy1n>ooseoo_OOqfDAHxAM5R_BC<Pf|B{t-Q$efED>h~h#=48a>cRf7~g;-q$lXTX~H
O3lm=gnVFt+OwZNj9xy-l<r;91etkl)a%uof-T}%V%<&FDB@%AXA3SJcC&c<V?n4O83yh+2E)M&cm!O0Z(4rv#(e|eQE#{WBQ?%)
bo@g|no@9DjEyRjv+{^&GdcA1R?daO2r=X~+ETgg?`skBOTVWc_;%}|z<%gLeWQR%1xgq$SL<Bx6cLYZo6k1u;%v}@9;e}Ivmyab
0Bn~ewEl)v#+<P687=g9MR#EkoS3R>j9VUWfgT|#OCB;b`GY`i4$<8Zd}$PphtRIIwO12*3aE!Fr;AJZYmBhN%hybOX*TA$PHHFl
Ru!<+)+Ba-?T&PFmX^RjXatRmFhsh}sA{+$<!3N04R`xCPvtjC?a*9Y%JD~&huVsHum8G^w0PM|{|{V;M73()!J=~cDll(049gkk
G-JgfKbta{%}L2T)Eht9=M>-I36>zbR>Um>&0)Xm=yo$U#&UIgzia$I=kl3D6J((V=6u#KhSiwjR0PZ){cZoJF2}5C8Zw@<F+J5=
bIF=xFkx%S$*&K$%fVJhkW9*pfk92NGm_J)WT!_`I*j(=@j9TL1H@cB7W-VSQIy2qs-#yRRNp2>V(_)-VE9g$VrAZnVgjX}J8O(m
)!=aqI@I?W%&t;C({6Yz51zH}LS7o-#?YO-2L-G<rVMGhur@pkFXy<R`UOYEuiB;8lhc_M`Ow(>CN%AE+Q`h_{7&s2v8z=#FYk=f
`{amso@dYyp#UzvGPhq-<*IPo@3Zbc8c?Y*Q=s?gltv*?^KTN+jZG{ocmc5-98v$tI*p{?(8*WFgOWwWJN!^VM%h~Gt!D9KI$_Tv
F9G#QHjs4Xi?2)Z=c-55NpaBEg^oOxNy7r;gdF6)c!?<LR2UCWUPw>$1^?tK65LAWAN?Z(lsa8D7?`M0*?_ZeOC@_cd?X>=`ng6f
zIwe-4c^^>)<ZfDA_8NEb+&;lPj1lD`&O+%)0olZcs}RCEX!H%>j}oKxH%-rp{nj&R-C3XnZHSZRL5O^<VZnT(5Ep~n50-2G+6Ey
Co8c+fpZ}1^Gp7t;%-;(3xl)FVogbk9pLt+N&Fb60Pq59=#Oy{O&b%aCmW%&KOF!z@@9K{KY$YQ(7KdAyYQ{=#86w#9@NYtG6T%V
9@j`j&9rRG$_|`;r1~H2o;6Rn>nfS}I?+!c70c#fmP6oB+f=y86PWYr-@h{|mkR~sq4AbY28z_X)W`!#t7g@+?z5iLGuSZTl`nWK
{uCqAW*Sdi+UvwFM5)2<f|i-03MmnlMUYGcXMqP|SW-Y9as(-7$E4+DQs~R&)~Or!h$?LeX_MHt{$(@T`HsrL?!aEvULy+f-Yv|V
4^6p813lWr15cm2*&yZL<3A#A%el1C2s?ex-XM?DWqzRNBNTS*kgo`#GWM{m|E(g;r|ky%B&C9ktF!Q|{XLr(C)a0xT(>&DUI1Wr
8{&><Y!uI~#27GFO|)Z%s_Z6881^-|?c8BI22&oe^H_zeSR5``$A-X58JpO3s5^TcHW8Cf$JWm$>2HBR@n_@?mgjjokhb{BE0fw0
NY5nYDcx_wm}b3@RHT|asDa8hN!9Tl@Q;_yu5+wG(gDiMaj+~mh{6&Mgi6TjC=PoLH{t9H3l+w98mkO2KIb%f6C239E@kF`L2g=K
p#*UM+X%4ADH6~qPJAqGCH4#aFj8xut8Xnkg*b``6&29n6))bbh7yGY7NhqT^*Cxh5%fQEk7s=u1=0~k#FUE^#847l7U^?|RFrh7
+;sZ3jiB7Df%VyniLqrU3RCEe`Nj;SVoi?kA#UkBgi5qteb3Y+8~_dbKMtQ4>#pSX0VtkpcSfOvj3sdN#=s0}vjeuthJKc@r#ZR`
&>js8r{gqA$2(PRjk*YZTkckx!GE4rYIRPw{`J8!LI5qDr~K$R2snas<92|WPaSp+v4M$_1~9{d`q?{F4if{r^4=_85IV$&c*mN<
Du$=Dx-Y3~@D-M<qSfce%}04nAuY3vI><3{C-Ql~(WimKBH)bp07}vGdn)0d25b#p7C^fC7FvN&bI_&Ny$=e|>2>YOrZ4Kv-z(5f
Fgl_li&?+Q1Ba3?BGY2tneYu;#j(=JRtKq6!;@RQ5-n&VuyVV+5I#BQBY%>;M^Lr<=NB+j+NQ^cYvmhJwZOv3oq~7u0+5tMR{1a_
DQA~XU5K(`Y{<<d7_1nX)@}WmgphnUJP#(Ee`m>!aXT2H&2!b;2Ke4O-``{q3t$|bhIu3}*PK#Hg@d4wttQhqXdLpL_4F~PNs~kU
HlKi6QdjchGgTrCGj&_TPa)BWffG%$2v+CmhM7$AEHNh+0icO?=IOD%7tGE8WPVHfY`e2I)TM&kC=?v4HZE?Fl%N9i0Y9>)Si~F*
x$&9zF6iJnU-rpY@OhCsMjB^u>9EAl4e?8VPxBa&;VmzV6KQv?-^_P$V!&jkN{Ler)?0ckvbn6h?Y=3$dRUSl{<;t<?58Ls;2LLt
?@?2}*Rgk#fo~n8Gn$PJ=Ol`~)JR5al-+6@s^9*0n>9(Gp@~^A26Z96Ye3HBAFgO0Epf+3stPh;B{z5lo}Ws`<{d+(U=Wf^?y+L#
uUA&G(sTVW3hnTM9vC2{MINQ67PRMl^|pY}K`rcsi}-;UR(9N?PogLUA6_>1?!OD|Y%T_}tZ8@Cyf02X&jF^~0gH^kn7+)^l6T^t
7!}SW3Ow)T_|?Y@Z~hFIJOx3Rux_@~XY7<FkV!kTI%Wlw(h-PGF+mo&1r@2Uw@^+$CQA2WbQ2d87it)!dd_BF@9B;r?P}ySSP)F?
!o+}nsAG{h6|g80w6ha%8k*??20oAnnWWHL&~<WXUj15PF3^p&(5WXiZa~|>uCs_@M6EK*H$=#O$rWxJMKKUN`M!IMt<U8XmojRw
Pzcva?m@}Oyi1|oYBud7{(Ne*JPCU$b}FFrS&b}_9BAh!gYF)Mo-P|kJNKj<h~kR{a9oQkvzV`J#4*8U<P?7vCWUxmMbW!io0O19
R%p*ja8rZ^k;@u1p@~*xC^Yg=3~6@O@(`5H&aCB!_q1|R#-AEX=^@JCqzurU*bPZEWgxVKlOo;sr>j0`wXM<=R0#RoWs1=V>&O=u
lrs0AlB&)d1V^s_QEn>~gu(d&hg_my(8g1R*W#xWb$$ai>6*5L{-80O(?|+qwHcT$Ds1*d2Fyn1Z7mlWxW=5I+7*eoR!HfLm3!tf
&ieC$I;az*I^8!qkk!^EUQdDQvMr9LdEgDAsEIt8uO&`vl#e!9C>cP^>IQU7{=hwqOx?UtNQ%h<)zMA$ZAo-%ZtIS!@dFNJx?G=)
(P3PN8Tz?3Q^S10*Kq@v&g$5_F5?TGdlm5!nMNA$OUV?7D)BziET&lAQ4c=9mGDKIl&V<gsKLaed+PSDKVHMAmJXs&u;$w)$yFQX
p}bpn$AtjVv1u<$<8OBlrM}sW*+2+gT{uc?S4(Wl-FH|^aTf{P%$;=T$%L}-v79Lx^O>;#e7o9E%beS4@jTwGWZD1brZ2!YxkC8y
*Aw|#a$N)rnr~rJ%nlga&|AP-9G5v%kJQJuT#^i5p3t1GO5H}gM?60sqI#9+O5E<m46{RThMY+*f8p`hhr*2ECRebcCDwRKG;+v4
gF|?l2IC#eiO`T$>%=7mS&Lg$Kn)b&37eLv3h>p8yd(zlu02x@4RD&b%a50BlIyY%e<<mL0l;;6S)CWz*Be=RxhtSU<Z^lB4OPs+
D!9c!HTC8uS(IpQ6M&i!ICUn(o_c)qwF{o0pRO+*!H;~#PFzwVvrI}ZOY2P9+8)zH)Sa|l)0yQVaK;^1xwhgjXtdNWdOG~AZRh%F
Ip3{LJ@o!dmhkyh)viI<fuTTTPlyDx6l)V8e^UKbL7ah2_Tzt6;EEy3CSC7!0lZP~7a(rr*A|LzEWusL4Be&OHzd@eA39ibC<O74
y^J|j{5Ktd!5A^(p4;2}R7lh&>rnl+H~hc$q!g_$2zS>x#ND!TUicZQ2Sll>b?9Hwp}{X0`=p)WaB6o{Vl2(Fovy=WJj?X9JLHB2
Joi=O*N<3S`kcO)vPCJuE6dl{1^3a&UGcPi%Rr~+mqIL-BxNVT?=a>yeal8fb{C-j^q;N`KRCb-Sg@OTGMOIF7k=D(FnPEydO+2+
ET$N-Z}<UjxzwXXZ0&Yhlo|e@mks730t@!Dl^ZkN?GXGrT!YN7UfUutoY&>_(iKG86;ech0d_xabqUkX%En?Fl!5>sq}bTO?c}S8
kEa%%uxYayAl+~!EwllrG5?ciL*a!dDl9dLz4HdByWuf<0L-uK-`Du}{T}|Vo-&$1lkW}N8Sl9ixV>aaX4TE6Qbf^pm!FJzf}Rq5
g^#wEa(82MrbXMzjSf#<<-wkThzM7g=|@R`lZm(#*!#*uL_}+n+!InkOlY;D=ZM$S4*>w%VtOiS5vd`AUHP*~K~ZiXZ7kLMTzblb
2Yp-~0QHnpiGgMI8iiVoJPm%Or%+j72CkEjulhqs+{rHZCUkDuQSvm~e{&r;qOvGJ3H_pYbqiM2;5Ef8S5vW-`!xYE9T>v!X^*-P
s63dRFzp*KrA|O0Zl6%=Sn}(Q{LL0NNo)&(R^9P(zqyteSE-{|e7~X^hOZ_!c^QJq=!iTthP8}qVpnDgd`>9j^@dal#0QB;OvMIU
`0n?hM$O)3{%VK71hq*p>m^}7XuK4|MO8OfItqM;O=^|T=96^921~sLbF93+8F#}9&S&^$s@t(N#Nt_^_!$s98a>BG3nvMk!A|s-
@QO=$_VQv0kG#bIux#{L0Tb}tSz`A0L7a9u2`XCyX?uy8HN)x%1w&x4`LMT62Bj&fir=@MTEL87Ss=MR%ZPMU&!Ia7`*v9}clpvz
f+80$<5)md@6HCb&)$}}RS2ltiw)HrzYy*9T<TTl>VVCRdPGot&I7$oX?Nx_gl;uB69upNpkXhY*@NnkpPkAi-eu=vpY_0LPxA=I
bcal9^U98(4)nqxdc>)(!>aR|yHCiZcmKbSz~n<@ku*zuihuSwy*6$n4ryW2m;Pw~61q3mfzY@uPYxYj{QQieg$AC5m4>}p6s@`h
J(mLYA9snNV3&iUAKG$LReXUn%GGliN?<PyqHw-IFOBqtsber}ix}<hQGa1!lJZP1Y#mWf8MaP0=-m7+g8EgiR>1}Df1Tb9CrZ?y
Z%xRTy>-yI`7g=}`E>)iJjHBH<|&fIh9%eY7+uWLMIzz7C+)YJX&BD53c*^#dJ^%-*m1cKA=jQCx7cL@kHL)`^`8^4hX5e!VAEei
<YaKTd5FRGcX<Tb$;}|e>0>)({L&S>T7QzN!&F<#?sq$<mDa|&&x6pE9PJ*}KYT2{8OZxa0$dVTJ}A13bt(e#w~5{q>kFA$epUc9
>np_L!z8TCcKg0{z2_>_o8%ILIs^!TN(=c-3hH!_H9ve_mo$^LEkG3)XtKpCnCjBdn*YVrGYoI?k^yiiLks!o1tKNGPpajd65xC?
53(tnI2e%S_uVC!Zg5Th+zzn|6+w>qsLUuZiq2_MQjWw}P+UUlF6i3(VSU3kYn&g-Q^rpIz>_#hZ)zuw=~mbg<%_<srxknlgQiyU
tA69&ecG&mG#7pRrMEA`AZBk=8N}Y?dNZI@p3|`%IC+-?At<!yEoL8DXByTHAG@E566#Ge8dC^q9KxKQGfYnpo6C5<7dbxlwrrTY
{H?u;RURNnNOtrw84Dq+9MJ&p%XKM)=ZTgU2eEqT3azK^m-S$dU^N2WP5;79WD-og%aY$!+W3?<H6W-Llz!7okmI8I_WH&t>+7)D
PXW*LO!iE{0`ZG^sb2VY!$J`Z5_ae4eALT|A(;GpmS07u5~2WXb;LLhc~lh7$Z&FRH_eX(@wVx<oD5Hh0cM`obmf|x#j93F*o<0Q
$_r7Zs5~GeFLu_TuWiJ$t_LWDm`_a>#Rp3ss2GCNLHd5cSuxUBEE`0YP1UGIX8^tV%Ua}1F*m<F@3qtB?8gHBZKaXNYxNul^0M`Y
Rc}}ghhbzWnaU3=JJ)#B&=3j_$5CbA^f-W-pD@xUak7kXv=8TiAV+<hmKh*&8)b$x_V}fQtmU4a{&9?K;qb5dI8lBpGC#|X^1iu9
Le_RG`C&{AB;^z)pRU0*hI5|=$<AU)Q|~y@=*cu28&<ng*cr|>!G$kdCXb&?^a>nfE46m?a%2t0NU8!BVqp<X4zFu@{rDE=$MrHD
IOp-yTQHhr2|Z=8{(+^1-JPD-8yF{`2~phue%;f3Xf`)i7hTtLpyf@|eg4#6IVnQB!0+l}jm(zo7KdTTFi)~)++G)=R^RYzkzj*|
w%8`p$Oe%VZO!RGMtV2Xa5~<be#;|-$s5eH*d^mw^FB|<A2dzd-&UJzZSel8!bV}Kah3YwlD{UOi02*(d9%d%^C^#jAa>!44wwkO
G5+DXEopbQ%cEopxM6?T!g3x~8efvsD|gvV29gZuS5ll;8QM`e<Fb?OSk7PIHcaolL6evq45*Co;ke)!e)tWh2mV6cK4al`%|SrS
d!q0P3E(tN4Z5A=%Lc4;U>Z}cHKD4uA!jC_XgzZmJ4Z9ElmNGX@J>pEM^b?|<JGTB>1mPqAu9>oBoKcnpnH^{hZWgkwnd`kA(<U#
l&+qIT8!3a@9nv(eB|`3jduhuP8k7Kc<%@U4Hm2&V(Mrn(Wh1s%JycH1i)n8wtQBmnUBCeibbbJu_+y&>q(=V-zL%9qhq4of143I
5k|~dhv2p)_;k+xRIjxlVMQ|H%VOqkG^_s#n=IcXP@of)#Dm+OH4q~)Sd;-to^qRP0`_e~MTNVO$`jaasD~Q0o+C<0ZP7n&Mi**=
QXtk_oQ%n*v@Lu>Gbf;e*8OFe3<{<ll9G`T{oVX*+Qe_p4Ei9=_}p7woiexko-`Tg_o40yQ&=irFiahD)I$-RQoBk}C>m+$+__&q
*lq;L{c8d6YwL?H%iaRT{-T~i$fLH^>@$TgR%+GCo%kJ*XZNvhAqj~t<r;nHG_?X%)HKB`sg3(O+-V${!paM7Llpe9yCeEoWYiIj
kUhW`IjBaI`^yjkA;+miKpQ?t(&8KKkyTN(G(zKN7Np88Bg!{z=!|yjE0A7MQ4ZouV(4g|Ajg&d>JW4~y8Q+FgKefP#%}6dYK3A1
^4~(MNxy%^E3tW6cWD^Ze7=I#Eps<DC||>mz4>SWuNU0djd<7z|7|2Yayb|bh<b`@T7=B-Te)~dD5%wwa2uK9$%_REP@pTkC3B_&
V{+CBgiT2lr*=)))uJrxjx><!462)iaT{n*uCp1iB;AQk#kVaHgz;&VU@IY-e6d4X4L1wGv!Eb!JsMEymr#_O{8-GYWnPGaK$KU=
-vZG*lkdB9I0<wp%7%haXXACkJJ9z(B{qj43WXz%`f}hl?u|Z(jTF&1?ZFmKaD1FZnY7QqJ8ap9%WR0=P}#kw&DL<&;QB8`kd8tj
px`a-msPSUry)JkL7+EZ!1#;EAh^#(IpE2zu8M!FZuJxyT|DLOKlne0*DREOoDAtL{^sgh!gNNukiijNx9!&M8_v?#{$Dp5CsOk9
XlP0`8KIaR*LItC@v@OSmrCHRKqB~GxI>MkOf0^^7T|~ID~h;Ca5}9N&$0zi!mQc^op(|DImb4qPhso-{clo1<7{Zw#jwyHn7#(R
b@iWY%kp&g`Q(CLUm33n|8k6yUO>P~8J$;D5?>Jwuy|l|{j~~<nAI_ynmli3NCFx^9=*FV!&}F(s~g<aCWK0#8iKXUNG^Wr+_%dX
vbFJ#fBJ++^;?3as$~gJ_aP@fRZW9sp2ow(N|t$pj8g2Y+lz-BHvp^0gMANkpR6paFji?nr#}gtfh!_&@aI5(p@*|uV3`wxxPy?j
ZOMXNn+fKoAb5JeWa+mqvxx3i&r`Q_O(Mj6Gq&8wKfY6&xLJnYImUusIde1Ir%f#^hlyBWbnS`@a>?;WI;ZSAg)fq7!3n||HMS;e
(M@NDjKRY^mUdH3CnO8+ee^JMsBrYAuCI>TwFRPWLf06sx}UwOC~YItZm-8S?$FeQnAyyyEF<K?n<h}T5pn+<f0$%h@Ax?LUg@{r
`MjyO&=H?@$I+qa%^>b1<?Z_rgz2g)^6oZLXFWWjN@kR3=d@Bi#X+b{CJA5vU`REW*I0&teI(}DL;~W`{x^|E{>HRE-#T;9&F|if
EVf8Fl-KH0g*>=h+jjx#{`oP%>zI!km_L0HH`FpdtZ4T<j5p7r7v01)zes>jiEj3b`4U^7tEC1oR&a^%$>|A>c|OG5UKu_p4A~6(
EOt50gL@--<)nXW?`rZ15Sx!HQY7DI{Gi8j2-=z)pHvsy7Ix69f5OkN283K`aO;_0VoL1ajNDDzN-kico~d*_WnV!;dSC;d8$AZ8
&HWlUZ5)b=6Iuf%dzEa(^7m>8$@-Z85yhFVn<Kh@(<n<z!A!CK0WNq~GKn7`C5S4$<ZpL<aJH)xxTy@$Jf64YnhVBxo117V?vw3Z
87^=Rn8QF^?h`eK?m7k`Lv_@#GZYbtI2zqBQ{~Ifu#HKUh2~rnft*}ge7k5L;#T9GxLlOv?g&qD(;`_Xd<za=NeNd=&L}2?qpC!W
8Fgmfx8<s^$h*^c50k`(o`bG2v#;7{kI1ge5;Lx$?g|ruWBr}euX@r4m;=s-gB-g-U34QT2^{aYmD)zPz`YpMtAFBl9Md${TJ{i>
gCAjG5)dDq{i^0|x4Q`K(G`VfO;R54u!Y(a3OkZJ($DJS0a2~m<#%_<0W5_>?rDQWL3EchgVvu~J$S98<ZUo((sP~3sSEMp4Dy_$
lp+%=Zek4gs91_~gWxaO^prS|lPz^37_{|)TBURB$A_L0xfW5KqC#$Fu9#|{QcZd(ek)I&+xB!ss$CaLS#ZOX#E*_&%a%%7YiHu`
QnRKky*SM~ORs*licFyYRa6fX&ZG^kxL#N6&G6-v&gHbGE6E#WDVB*X?XSnlfzE!T$@DOBaeVqI$d*4`ToNe}frMET(t{}t%n1}&
PasmG)HFiUPBv6T!M{0%_`VPn!CV0ezR3{Gd_n{{H=AepiMbC4bl26A)%Z!yY2Ub43v#Q?{t;tVU4~HlYMCYohJJJY$vb~VQk=f`
zCw=8y)wMP#y7-k)4Kmx^)Dij^B(tPxq<=xv&Whbqyu}hthCHL(0?MrM(LQ=cA#pmM{>#rGar75zC>7I!v7B-MH+X_vKfTh6Lp)#
9<oU<8P5ugGVs=(W7&H@ydqZ{xqjwdW=GE0IcJ#9hGHp4H>`6O>Kq^fU7dbkdEmTkRz)Fc4<p6$^8GBlm&8HU<Ax~16zjB|pXn|x
oPRG5P=!wwHABinoX5xg3OygG!zDJ1$17^Zf&>JDWEvlv;DZ7hjwLto?32^4<L0YpKAMqk+RF-P;2nTE_$`9e;xQZf_m0lE+JN+q
^U^?No`cLjjn8qqfY?*>N$Nw{EQ^Z#2d7UW#*5B)NFr|yDd90TT>7^OUQJD)f-WguRuN8IZ8-snrK!X~MygI`iBkMii<zxe=6OmI
g`d=Ib*Oe@3*Jp7+G@DOy*_z$d9xz*kodYLtMTgj$B*M3S=|t#h*iyBTHnk;H4Tc}Qksx@`s5Qm3H8|GSK7ic<Z`U4`<RTM|K*$*
W$?*2KGPDW&9r&M)Uy0=(wnFrk`bJUIT-fq(&&~vj-AxcErrdJdBwEz%Re^yYq69{Cqu=hVcWoHVE+?s2Noi7X+)JyPt1AhSPVY)
!xMK{j8R^<;n9<z3p~DdL;elZiz<A6<%CK(t{t!wGzQ?b<Gy^jYW0oD!Oc(mD9qjUG>DmBX(}`legWd7{dje0<3ppYdqTcFE#*wQ
(%Wq_Dxs^aEzz9_cY})^wcz?Bl4Q49SESQIc38Q96+~BihW{|GdJLVrz#=3J-m$Z2d3Z!1x>0LriES%10SxYKlwY>gg!P}<QQ!%g
wY?l#cx8kF?#WST_c(1Ta%EJ6l?<49oK7a<)$0~^9>!JyLf&Z3LE*t~92w~OQRhaQ)a$4dS7~Q1CHAfF{?tq??$!{R;Xaq=xRFdR
rG@C#gU2Bw+s!t8zHF{%62{I9MP2Vq3Kdo60mxaXnmzMZHuiOGfH-58n{w2J?IH#mAh|#5k^g?Zqa8#Mo;b#YEpgR>*JyN`#BMQN
P*V4if}-VrOmq~LnT83_+oOz(i&8(Kd(MC~lR1;Y?7|kP0`_E5KS5yTIs+2q&<MAnyK3uM3=(SX^E}CnICoO98L%WIueZ3+!ethU
@Mj{gyH+-}Lr9Qtf}%-NSIF(@I3L^uXXx&rQf3jU*vjumnU@#y<Z&N}=01zrgZ9oO)(O(ef71WeG28+j*McWHdvxEa=pec0U*G-R
cq4gQ3yRBMw~$Fy6$%5E&a8D3n~*ajcY*zz!{{Y&Ux0%p_yOf^j*oj@KIhLm)J~6-4Bg$7WhAdHg*6Uoe8vOeMF-5BpRQrmVc+K!
_V8WWpJ2*3dk#7x2^VNx!}ct>No=MZrtyQ6cy8<UhBjDbj?7b4O5Yh*fw3iQ$EiBlU4f406qk32)K{#_q4RiS0Ar&&5%Lb50CCEY
2Jme6u5N*+b9ElH1vp@l%lE1OQIxRH+gdytPnt&DmPYVQ6C5S*1E=^H-q=|i0Lr|I(7(H3^Wz?6WrQ96a|R@t)2th_7kLc{=Hapj
POgA)Rwwb{e`zD$wV+RJap6--(%b25#aL)oR%g?t2oNo6;<{HjF?pA2p`7&!pFWtI0>bX6Lg4RX8SNK5h(TeizXTPHuI`IiwL-A7
Niy;3MYnxk#Y@`%Q6gAZM{Z1k@;?!y!8XU0PI*MW<Qlh*d}>~NIeFHp`3sdMoA1NXc1ubLL=HvPNMrd@2p>10nRls5H0m-_7e=)F
xDtg~^M7tz4F)bP^b`O`tDSzdhtdtn;5zI|v?-twrS+a7zbRMu>s6J%{7LGYKT@aC$FOdYrNpU@9V5xYV*PU?^6K)NOY2i?_V3I4
PGA$JB4or7f@R*G!_^&PC-N~JV}w`9q%pj2bfus(U$k*~SRS6fRQ=X`|H2{$zKrM2TwTjU6aKYwXMt`-%Omp(V<3oCcCLdwCTZgZ
8>=X->PSXIN7$WoezUxqDRk!hioO^8m99?@`LQNrNo{(Pp!K@*Zs9J#wEre*)O0jM07#0<$bKzC&rjfS3ZrC&ayGExbGr+RbZql6
;vrrKD;@J*6DwfQGB~;lo1WfvPw=3mQ9~V%ikJ^C14;Y=VcNW+nqJqH;UwlP-CZNO$YpUbZ&2#3Cn<npjc}RBWX8yJu|f*y#B<TS
lh)E<*83gU5tIWEP>$eh#JR;>qBD6W{A;Zi;n^@ht(mSZh~+tupG(MQ1_)eV#+{Q06GuhzNUy$uL(ZvLn#TK#=_VOs{rhZ5Vwf^s
`L9nbQ<wRUX~D@$#9!0eG5t-&^+089jv8GuNIwu8G)h41h;W+!sOz!$&IT8DRUNk;(KD3l2Mu_u_(rYeo5*W5ViP@0fk<)0=&FZT
!Cda&`(q9|)1pP0kd}kE{&xf~<BW-UkpI~CKsd5{?sC8?YAh6WL#D9qSJe|6mN-R`Wg=rfGlJu?VRToRxQ{HyouLP3EYtE{B<n(B
ODob|EL}mNdeVH-W<M(wH4HfB_c{+HMKG<CxIk0Re;_2TG8qF(w`m6m)runy{#KZ3<-;H|X2a1`+?V;c{U13sBgIr+B5%h&nO=a(
J9F&tB1N!>*c7<~u^doqa0gt)Hk`wW>1XwZB09X$R-)a~^YA#kfdGf|pAX2;KBtn!?Oy`(GDI)7$T;Nh_X}MV-*Fk%lY@Jap!X|m
<f%twH_?N(Oez@9)N)j(F@S;JX{C*m(Mbir3HRX~Q}|<H2?&AIQfm|z06hq|JB5KhE;P900K2%p%dK3cR{BgJFq&Barj{6I1H_Hm
UMn(-opq2Ll*?S%Fnx~`0|0}L=Clzg_NC%a1r7<hD~Q3>?#Ppu@1WsE&L}@r<g-x0ZiwZibg|0NH#bYQBVFANi<4;n#eBN#NZXo=
dP_7^6jXqa&`nwT7H`GZZX6vSo$=Jc=b4}HqwF!gOb<)L&$oe+O;dACY=tO)kIy`{4lTf9Q-n8C%E<{ZP9?e2W!R@9RH&JLkP;^U
H_83*Zrat|g$I$Dr8PR(4>Ez2BWYwnpsO0u4oOjVHp60ed2gqD1Q8MP0I9;Fr>yBcH5B2Zh-imf{<;1a-MTl0bF+aT9t@Wzt49#z
FD$weK($S=@@h7VZ-YP=F1U3!M&fkP({Ty~>BL1wEiN&dzZrowv;ln}eMMql{CgZM^u>H7D17GX7|haEn2vB-b<WaqeFJ;453QV2
Me#|}5X^pk??z;+$-^E;RB0JjMjh@m8<c<alhTcV>a^;j)Ql*}DLFe8px9buMgfsU|M!Xk<epu`;HxL272H9?)0yjxxea<wJ<9<r
esgU9LhOOlL1rVN91_dbW*cpU`kMsAV5vOa^J+UK0Jat|*Za<{=YTVo;x%WDlcvu66Fh?t?BTC9xSc^~l*esAP-lxKPlErI<5*Xw
U?8U+8gYpj2^L|Wh2u)s{ZDq?-?gbqATdHg_>!~fPlZ<0%q+a!+;}0QgFO&rbW1038A^ZaHY0BRwb(-RI2`#49)D*-g?%Nf0^@CF
Cj@O8z+KfQery=>%w=8La9eDgAnh|uj($rXPe<DQ24(@{e(Ja#v2}MB-sS%#5$KY-X?$1Xe3RQlbfX&C0N{-x3i7_}ecW8d3~7PG
i9_T}jH+5<tO2wvWWYGCV9V{3=RUMFQ2aAW89|-y;QKwb4xn9ghB)qW0yZ!4<o+~B8pm$oe|zR|^1=2o`+|XG0xxPq{>5H!#F6;&
-6l*Z>JL<egBn|!Zw);fe%4LoX(hJu`fFOJ7>1wRmswZdKxzqjWmDP?)Q^FS>`lSu;Y)(X;Af9oz)2De^&XB!=uK|42A_$I?(yo!
?XRx<*Rlf5m%e9`!@xyF5nGF2qc>2M7R6Sa*8|*4hRV;Lc)U~DzOrNq{A#_A;tGz59H#mcDM>zA&$i!3J<WXgl8MWTvb!Y1Qqqf@
JB(1p^QLyVXP@%0kI_WDn~y?u3Hg01qNqUQF)Ua9WhWbXXSX#~5@rHT1#Cu}%oT+imJY}wV||jS^KR%Z8Jq6S5ImyX{vQZJO`%ga
h(qN0|JIZd)YL=`cT@32zD7PibDdAOK|}sQ8K{9iPIZ|+pjfCQQenbB5$z;(+q2H!=IL#eW}1~(<;>%YVXeDc)SJtl+>d1=R9^C)
`?cV3kfgoR(p84V)^7yrT(C+{c`4XS%|l3->Y`?j{8ZHCURB4F{D-oqVjUx|){hG9Bb_+@hLRryZwt<kzn_vGi~Pe~>h^kPlMoBF
pnXSdq|F-KJGTYU*u9wsEiFZhm*Z=Gc7;an13015fP(l=t%vI3Z`n7rb!o1j0o>m`@%Fc?DO==INIe}ISwL{d*J%oD+*PI6pM^p_
$g)Iw9v$N;ff<r;rlLjL8el=2tJ3Gg+Xvg*Dsp51?muj{##5|iI5TJ~%RB~=rxJcGWiVeZXHQTf_GBRFm+$vZL2#a@X}b!Xp}IUu
CNZ*k=yDnZp8vvD!TFi0`%7*{QD3<{BEPQ+f5Tk2{aLu;dG`H@y*h=}tDm;sKGp11#Y(0rAi|ukqHQWaUr){k1Fe5$g<ID)@`}wE
SZP!}yy{I+8@o04eqB@PU&diPZ#^!0oSvd76g|MPzWFNeD(;>%%w>--*1(2nM7p2o@(vjHmxe98Gp?{wr#2y0I-7ZC=%1aa|JUH#
bWIt7GM@N_;k90>LbGH9ALIS)WY~`|Z0RE7(~mPpYb@)+qfc`dmK_AogC^lfAfBwoZGxzaxTR>dZg;k}epLw)Y*33QHKuJ#0`ODL
fG`y!22Fztxsojy&7D{7Gitb4XYw~22En!HVSjs&WVU-ozjKMo0y<a`WGS}VNiN!Jw=V(mc7yNKsKqM?(0#$kGI+hO5;KwGCoY!0
Wc|%CZWg^dyxq6Kqi|$JV!v>5ErOt@mwUj!<bVz>nBm27J!22PUac=zPxt~>+i6{bFiMBl2aq5X*w|Oz<$@tT*Zgec20MV9B@p8E
_t}F`hUNq9r|+A+FE&oK0;wX+fzr|oNVX=$1A;>FtJ@b#*hYK^=$*d5douO1nlOu@<0}dN#w8$ghnzkT9$93v>>n~>?EL_z=1LWC
5wn0KwG0wyD!n>QNFsU{xnxN+`i`p8ZE`l*$IcqDh3^5NJkmtPony+iU+H1~WP(~e96#5B4lx}DgN`nb#t=%h8(E9n_ra_MOThAr
e1-J2EIt*1q>phT8Zq?l8h3qoVSP^oxG<aiebid37vtT>4vyO^Z!Ml5-Ep0rOs6Av^bcHRf+ZUkz8hmxTQ<{OGE#~b)SJ#fL$NRD
h%gz5=?Y(OGH{c<(o??_)nOuWGUKQY68EY2X1U38T6WvYXJ1PUvVA{0x{!>d=M$-ivAhs@pKqwrnQlm?gW#qG4qwX-@V2&Ovl#01
zz@$ny5Y+*59sn*2JFxN^^oo2V=<1a2GiXg%DJ?&fmrfeAwV6Y;P`<VNkY6m&k@EW|L&i6Z4wAqKldYx#^w;=@|v48xw+8FJjc2Q
JJj70;P`tU($cxqiG_S!`rYieaAWFXZQ@b2%L*X8HO5{(Eq6!^Skb%!@=}^kgx?JfgFG(Sj^#|e^|3wnaPf^Z>5|5+5$XPRN!x$N
W?cORI}X?W02jRJSbcZS)B`u8@w0fWVEP$}8YdMRgHW07@xt++R)7<#o`);qu4yDTAu8qvSsTh2g?6uJsQ3hJX4-2f`>Knnnzvqs
%kp<;WM|3~RE>RG59Na}&79K+*>AjR(6tgvH4$z9f?O%|LHTu8M{<9D);9rJ90DWs46%$IRwg5ZRdD%|p-b>;B5cA^qbwzGnO2Eo
CZS{~$aeT>T!&3m_DivFH+M@t-vnD2{Qpjg#F&}1$K`dsgm&~1iM>=QV(!2*TgpCrOSKfWJbWkbOtSro-7be8ZHTU8O92h-NRYpz
JA{?OUZp$KrQID`UkWlr)$-_is!<(V#V7(oKszF3Z>NQ=9D&H^Pw1q{Kg>fnU@=>vamBsm9<M+fOa)u9iwF$o3u?)FxIMeOLV6{c
@VB}F`uQdnQu>uFFuSw_B?*FWKb>NZue1)KBm)+HHPLBF^Pa5L_g`m7i4D8k6>5}~fj^Qg4n%I-A{iM^nM^RIQHmblxwi2zwp1)b
D|S-&jV0F>8qcjB%3w1>#)T7vqnkNk<uJ*d;|CCX$pb2Fq!nIg1Y@nIcPy+t6kYAI<Wd%;x4$HGA<%iM*eXiJhRC3r;`|luiz-!&
C8yDs4^TGG4%!maiP<th{V(zqsk}q}vDB2RtPH=d`nlA)#yVn!ZS_NjW~w{^sGC;@XE$Ge!Q(A~@-!F8(~X<jY72TIV<~!63esGz
X$jy$h;NWQ?*T@@GAar6h%|UY`Cm4DqY=N!78L-g1>sDDd(-GY;8u9)i5IX?t3H$`n$PsS?kRz;n$FJdg1J)J_(z{-1!(MRRQ%S8
m>*1^@?eA!KcP=AJN-n0S$H4Ynq+!Ba|HbzA7wuz=uUh8L6SMnHok5ZlIFEmCt=(31L{91Pn^06uFi=f5m=QsLlfb-Yyv-8$2Sxp
K`NZQ-5P(Wu$sjDJhF8{HOiU?4E#g3e~C{d+`{i~mgD9<&$~o3pnll9r!7F&IE`Yd`6pQQZ95+_;AdA?HZbFO7D>#olVoHrzD>OH
fh;^hTh`v2Rs=W+ftvXF$op{MJn8OkQwY`g<0FmAQhH#YJz`FEiPGY*ryDD2vzf6t$W(d|x2?Ocv>gC-zy&ybwevjT6c+lUipSxd
7+}bs$MW9fN7v5OC9m~;c<|Qo(_gW6w-6d$gN*OY<ve_Ir3OKfkT2L$g^Owp(8M5)t2MbfkE{bs)q;oH@D0YhB?$dbS1FS9+1BXC
AQ?M~s}6?Gr@P6@aw=7k9`zywyT#dfuk<CW`+29~zOu500G_U{WL?Vawyo5<HU!C{?N65#kysZTzudXXpgvX{4&8@@EsHa*yu#N6
SVnF}j|>a=dGl>@8^S9oMsZIIM*;X@{C3ZmHi2CFq_DIl*h`WEe)l%_h!St=99SAU{|qQs=yUnRp)YOI{gq+ADdhP%=y9t*WwsXI
^UsDyaOq2QfwUP&bo*L@iXHe*nMh2w{ui=nq@kISq7?_PY0*A$GZST3BeX~Z(6_x3KuHk3(V{c`e(s8)20=&Prn}X^E5Qxi+o)3%
a&e+cZid`R`SgbbB(WX9Il^WTFkTg~$hQeehlbJ@Nc@XK>B-{sUTF<d|A>e9E+y2S{#m$gX`W%KCpOY6$a69K3ZOy&ZA|YXeHvQ&
swie8Sx_Ep)v034Xl2yc>W_s9E#*J@sxYLf$^|^n?w^1R+HzsjV1W_e!KKaIV@^8g6mN&M;F)cwpD2JbRAQp70u$<uFOhU~-{~Qn
vczK<Yj|9EyR#q5bY6h4zeoFbw`@;0YEGN&_U>>&T~E84>t_AcAe5Z-@Np8uI+XqS6P01ljqk~*Zk<8#O!;h{Y0`U7O0=O1#m_Si
evOeCYh+WKk51+t_BocES}1p|1bJVrIT`p)dx4P<@Eotbfe#8o{oCpEFU&wO1u9ljf8#80of4DvR0TN{wS=&zS?MouPYxKftwAX!
&kW>@H*yImnATncEGrFI<S7sUSA>{th9yuAfrp{|rQy?e5C9Y`H*7sCIe{RKZoZji&<}D`=cxGB4s+P^8``)YxC*Q{`P-+4F}Rg7
b_7q_@&Cy$D$opce1=by;gX)~LN|xd5#g9%YTJ01bbclnJ<sC-vt2{`kCuOk{Q%uapr$XgNx}t2Hld~ogR~5E6TrO)cwK1sieu~Q
Ac?y58+jUG{K%X$K7l|Q1TVSbmDJ$)G#I)7wzcR**xd1r#1^gz^)nspGYPc@nw1uc)MU^{t_q2WQ%Do#H<~H5>}lzGbHyj)ruznf
V&qYorsG3z_mF9gSeYX}op<yx(#Ef~l&I-2wviD)ur{|#&de=cpm;6Mpday(@dT{wI^SyZ3<q{v8?lLT-bQXm?eOYzLLz(A(901@
=8e0_ZqvnQeUH~1H0(}PR|4)%SIW5J%U)MeM+!0}wbNWLk-;Mids&M?GsD^OOI)10eU0tA3HD8iNdiE-!H3vbbhjgHR+ub0n=QCj
VgoeQQG}ry?O5@WW=)AH#J%BVTn@2;Q-3(%cCKWd-PKJ?OZKUP!a-GF0b3H`uSuP=4`85xfcP)9(irVG7;PgPFczb0W#~pV1U8wQ
6>jEQ#mWJ?5J{J?!0R%7`ibi8cZS{%?VVC<0jfy;@<8MUDu%~BKrbC0Kbb3|7+4IzNYP^b-$ceu(6usRSGW~z`(v4k5Vf9^AVqz>
;!IL^2>x!QEGat>pAb~+?ljP3odh0Z$Eh*6KDsxxJS0Q|OEt<U-Y8Nu5hc^y^kQ2_HyD7s-1hig;pE5<#e(NE2txlKm1R?7$H8}8
6ULve_SzWjl;t4v%{wEnes4gAbTN38Kr^NsN|iXlvH4{SL+jp8jK9YXb6h0R2f}E6C#nfShn}~YVs6dc2SLrORlZF!a2PZ8bqcMT
i8LtxgmqmCh{XtKl1|_^KK5opT#4^d=lhCo=LZW0c{es!?gw&6&6r0^h2Kd2J<N)>pBe&hvZY{Fw=n)S(9nO-&l3d-Tj^aGt9Qy%
*c4{<655-3Dge(G8&x3TozPL6`Aa<Uk}Jw~T}ez5?-_6WdWDG-3hNNkJ~X0Gq^byNm1y>fTK`1HZZO!^>HdhrW-9U$w;G{^<^2pV
Ix*vtYsWLM&`Eh+{RC(iUiwmGM-wwth>n_Oi9|-`%SJR-xYAG2#$GJ66!BC^9I3pZl0SgQS7_fL{(cad@}ZHkvaYnWtX?qMz}?u^
oOWB#TfR!vfn*Oe9cey95P7U;?GH>M|8L;etB{A1!41w;4k7?}H&nq|KoPROuWwYNH!PT!L!1*fe1pcX%11+s)yZKs`Rc#Xj6&n5
!2a7~)iGE%Y~J7yv$oy3T1?Yl8*H*nLe`>?RCF^Tc)}UhIEdjU=JLHkJZ%6K>K{oM+rvdfluJN45wo(p^b{<cHx{-$K^0`xuW%~K
&#m(|V&R5AqjyPNho0zHlgr9<qCcG~(OqGnn)AIY3Ow-<DXg$|dENC*z`=EXkOpb^V}))>ExP)D`U_`b(72B`V<e0}qji(|u+#|4
OVWx;$FaK4E>)KK-l;F6+t?P%yXz_|>>QQ(R7SRw39zMUS<1S84m(v&HhPkh&N5TS$xOf^kOcQOi&YoC1KzTagwO(Wf@iN9M1NZz
+u}#dNKRK7tQwy%WY0W}PBM!f0_e0_)Exz|kqLWhqqfscOmCiT0w&!dfgz?gt|&18h34TC!-`tXWeh3=Rl@tgzv=O`t{Ce~)RcLY
?X=tm=L)d@>+UfWr4M8MiJq<_e=~3seozh_AoF9SCzWf;0VI6+*^CD!iZtcN0G_$;RZrVSzNvrL2!JS?nAB~}l^&&AIvnHJJE^4y
)^Bt!;Q6T#&-EwI@d|crytCR@IxN_PR<Q@r&6T4q_87%mor<qGAy09d?XsCgr()_RNmtM&3MbP|eaNfmZ;<XGknPD0l$icd-;CjS
@0Hjc&6@9$uXM;_($vh+bRi0Jx4vy`YpZ%8!oZNgQNDI_JSlNhyjxVM0^JgBF3n$98hrjm`|)AIq|6*i=AzyfT*YNJej@}b{LD;S
^fF|LaA!ZpnIO3_-=0YbJ3ua@u8Gfc``gLuig-}DvB|~IyDejmC5rVAG*{TKJ+ErhhaC~BAQ%7f>r)Kc5<`4~oV~ele`O@vDdmtv
r4G9I(D8}^btMy2JQ@oa<X_X3je5v8nE)u0BX5Xzf5{3aGrH4XOVt)GNaok1H}kw2Eh1tT)|JS^)jq?ck<n2P)s3Gh{>|h?!QYs=
Xu&oiQxJum3l&#D09<0TR%F=-ida{?2X@O^eV~U!IS5Py%{gkUh45^4TPo^KO9;B_c2Urlp$)#zhYe*g#>r-cC8@Qc{d_gfDV+B`
d2$|T(WE*aACMrx+ls%rUyd_A9?}>%z-WXi{WL7~!cA9jB1aN&)}@)?=;SD<0q;qQL+R*dA5-e)D3bZ6^Ty}Z@%a0gB*K^BPlly1
<k(*Uy351P4$CaQb8F)~$h9P|Xg{^uU7%7}D{-ZU3BDgSdD-Kz?1+O{B43kdCsNzYRwIHCHEjdrb^7})KHQGf52P87L-;xopYLW)
^p?7O@+RA%sb9@fm&>X{#VSdt%xhOv6ocYv?mYfs2~uIZ7(R3a#V!?H*^?jMGJBzIt_5gx4}Q~tn^65FQu2{i{j~P0vn8J3EpY?+
OEdH%-`YS>k=8b4!K#n!enhXyAn_|=KJgggBgyOO{(hkiwyz=O@ri#MKr-Z)6h9?swTRTAu%ZK#(SI{M?8Tl(AOv;z(~ENAtM5=V
n!9WIG)&q;Zx^IFQ(s1w)jRg3Q2<Zng>h+&aom!mM8<@s8%Rie1}+S=09iJ&HQ4oqM3*NDbk+b@3p6}Js)ro%y=BRXZ#Al{`1533
u3o;7p0nT!*1%oLWW}6b2%A^(&Aa_y+?vmtKaz)}+N@6OcquWy{#3!G=e9})7Lgywtr^+$BV{yA_`JLV5|wo8hM`u5h8f<10Bmse
vJM30laVb^|3k#4!TKSs`xPJvR?R(82}~KTcdUtV-Lbv6*FZ0Y_E6c!953J9dum$&Yo<Yqs;yYbZ*-MFypZW>dr`TCG1kZnsrsmi
EfX*fN-A2=pL5h6Ov=X$3IYI#Z4;4{I|h9km7-9^Tq3NM!Ods!nxnfvukPA7cC+8Jv6{<u`b<_HMdIU55bh&`Rf=8B>+rBgJ0U>A
ds88t7qdZW#UxMF3Sc&q`Q7P29ddGyYhQT6J7a^lpPi&TPfCEe@nMpx2;Alylq*l_?QnbfV=QC-c;3JwyDY%{cEqL=(Y&8w6)cEg
e%0m!N16AFhg=mTCTNb;IV|e9s!XL<&ijY7`Kh>ohi<AhH!H#u%`{oVzZqvCj8{bj`ChoFgRTF>nH8|RJ~PQO>2B-pIj|TBG}>rC
<K*Zt_gePu=r@~J><>BB$v4?(LkjjFJ1VzJVUtL_))x!t>=TFiIE`We@;YGJnXN<p@p)9PvcUb(a$&gU%9yn9x!idauYGNFvNA2k
p*I$xrL3N2V>c5tVngdEokGf(Q;0xf*IwetY<M7j+IdEY3EH*qvURv6fNvE<-4T3Hfv9DHH+o~_`?#YBmH}ZRg2LpjMt49EPv_0~
g+YIeK-HoV3uMM_J`w#&#2&(LKtEy1Z{POz3tS!a(6bZ#%<J6(Z3)9=^t@ExFHTC!!dsTFa8XvHwE7<zM#l>WN*0B{52s+~ELFqx
^VB~q>!_`Z3*i81?2tj7P!~ztaO;K(zN?HwF0m!-otrIvbeRFWS<Ek01Ex(nKD?GM{>TEhNRKtX8V9@yLIb2^`PV&FE({3{Ct;tY
SkBOtOY+Q5$!OwCM_hZuulTi)r@`txugcMr{+xF3`7wqBv(+Xn<q5*s_R79HZX}An!dpOXYV6+4LPUs5mfqN1GEL3ZAdwvkd0Ec=
2Ya}Z)GOtL+U$qQFupegqCnnDL~KJy6g^o$W1rZ#AhhR63UMkC{_40=%!Nn5R9IOV|2<Sy=ga&#h4udW-zC3a<*&7YCc#A_24tyA
oJnHHej1Uo1QnD_xyIBK9~<KJtNWzE^&6tZsOgXb7xbi7^4%!FdHBIK_UrN%FrBl?4fpL*3``xU4PV<<3ScSoxHd&C5OOrIi3`Dm
^JgW`qr-w7nO8fi^31i*P<6`2oEc&)PVD}nqyd8S`$N#Etmd|n4u4y%jWSl4U(huA-@xkR5fCZDUP9lQG11Anf}c&zs(nN3xNeD4
H6Q<3jE(NFG+T+Exy>`ebFD?Z-gdORUU`{ql=vkVw+jlhjzduPjP;-xtcT5xl;Ldp|HM_pBp=^7w9}f?XcRl0xliKe)lMxrZyY)&
_aCZYTwVqx&r0Hr%@$FooNjyEk%?hB=_iVf6=DTl&3JcR;(g<YSYdLE?BUuMUGq%>S0g+~-!j7#fAxu5Gd(F!Ym@OtO&xoofYf~B
<a;Dd%74}7mGI5P-q_6;J|jT_(5Daj&N^9@S8OM_VUkEbwExv}<cbVxe#^o_2Nh>2>{-04ez*wyYm1IUMZ88OIx5X>!18sjjI~+0
a+VS6G>_hIZH#lO+?0`Yt;eVrIh9+F%YWL$Y|d3`1fERXA1N?qRR%@*SU4(1z5_aOS*xi(O-go&&<(oFP5AKPP5_g@CH~136`T&B
gxPYz@RzWt=}hu@_+NDP9kakRUqGr-?P8SbHUJuQe-93_OJ&ZsE=4U;2H&na)TQeH*f7s6N7yx0F0RZ|e6z(eZw@jHK_Vr;LC*)h
Hi`@3D@=$|%GqPnjxZtBZj*SdnS!!wySdSxVuSmuEU5LM2!c(37`;wy-o1$EB854O?!Ior5f`TC>)kLAR)?YmArtLF*7_Td>F=G7
dfkFF-9wnH=1JgSzoBlQNqn(^m~|f~J$ZvCJ+ks<jTSCtYDDumle$@gwBd?>wc^`C&H9E|Z#b)d3fAp2aO;aRSlb5aFNa{X;c!Jv
MHI~1+xv%@u<V-OWDJ)%0itT)UoPTwUpSB2-hr}C7yGbL*2&@wR3fgpy&Bdj?Q2_-p&+btwes?fvc5TAb6LHyRLR?=TW&lVwXFaY
?WYWapL)u1AA!QV?HLK4DZaknqI0{%YP}R?S8Yd5zUj{~q^MUO#kDN{;CQhmk_)wz%K)z-(7hAH3xQ+jRjrrHf>+qDpc$t@kbFDX
2RHwE<zIo|M#IL(*Jtymgi4dT!JECx#zo0xt+dZ3qm|@nq>PvM@=e^C>T-(8b6g~z^E{W8t%;d!{|TB99CZbfY!C0WFWg9BZtXcx
qtu0%p7OAkash=|xQLt1?$G;3n8E>RqHN(jxEi3ayaVToA-9w25@`W=2+zND*3AMAqHc#A;-N10Y<3P=W=t+s)Ae&D_D*|v<51`0
Q7A;g>>I@Ww&dfvj0lUDi>Ufi`A;IW;o7eskLws0cLkaxem30-8ddgCUYB$6QtIn#qdAlG<u?AIkR=$?+WH8qP8&3wFi^u6_G;nu
FQE024u@LadHCWCI5_o~yDP=XtgDOVqw7%^SQh!yQ{4$5lU>fGhMj-)fMzPQZ}!+7NZ&@m^?OT=Kj?zJLAwDanQu$Yoh)Ux?*X!F
{LUNvk~18)1@nXXMnt7H0ulNjVrqk%5fa~iUY?z)S5h_4mKW(H3k4m!vfMCDM#W{Se5zu(QdQbUl8OxQAMhd9hu*I0P@O&%2oo7B
Aa7Sag;)20BR$@c4r<M4E7iT#`e@iu1MN@T5al;ux_igS<mvjbaehF3udoo0K}$;lQI$(4k;a@Lr;pJ`4|8?SwYP)OLC8AUzsW#0
>r2CN9}j&&lr$NPw>?AG{X?<wbj&F^6Ordg(&QW-cE9i?ntziLL4@P*$3Z=gIk$;8h)C>UQ;ntViJw?|Rk=I6qEL<>?8PXxxbk^M
kxSM-PnV%lc+dv4Ad2M2#wu2(Q{aOAKw=*6Qc<;Rb7+#07>O!(m|>>j<T)2OQpPv(z|JR6{?LmZ_ufOsyqR0$Li_5`PZ>9wxBGJq
u(F6~c*kGD0VupSPfMv`84UNcH`D~pW6}9t%8YzN$}W%JB4VU}A$VySbtr~Z_k%zC^Gs@(Kn$F%8aNqXeHb)>x}T}5W@G}su{2bb
jFRWpR;SRcDgBjkGpOWBkHVUDCEd7mbBFvr@g+l|Nmr-^8D_OY`0EW%NcU}S1v#@;ib1t3Fr;lm)Chx03@ETxInt8+EzPavN!O?y
h8)4noK^d(3vPF2xwhgtW{4C7szFu0Vl_midy4Biy}@{#j!fc~cnB;LItn(po~~OD;k()W*{v}~+a4uqLH%S3>&dvY>a8kKWVpXK
s!s@XHg$=PCuQswRT&nq5`odCd$07*NJ0$1nHmOSTjJqL!>}UOE~kDkzu&R4XYy&67P@01YjFCtgbpP#k4^2A4Ly@)r+<*6SHe3+
T#M$`kPjM8ixsC7o_o~Y&0E4j@9_uJ%()prdH#CrM^?yiafiX{nE?lcN(0y`a;7P?+Nla)+=9iYC*{-m?H6zpQbXy7DlsQN-dXE<
sLsThg_}Bs65}%gsFYi57Xlu$f!(|8v$<;P*2n$5m4|TKc`M!AjVP1Xrss7VlKwuaRQ~9Zn4Zj`4B3T9+rYL2_SRM}##RaJ;gBD%
+&}tZe0$4e`lXyr3%a86^k*;-jU=H&q2r>NG6P1bTarE0!}s~&r(pD}MLa-`I!EUfORE08UoYboPT0F(|CKXCpI&L<;nE9NuWX&b
cc{obx1@?V)4*aJ2<7{lWMmGi)Pr?!AjDP~pG>U?wfEew1!$ir#psgE!Z^;w^+W?gf({LiDGWf^UCwp}@wTEZlP2EHuHgUB@|=73
VXkK()Yd1dy6V{_A3}U)Z3XPImY>dj0k65WC6ybHYK>svHsb8N*#R#asIC1B<`TtewA{F_Z@rZKNxJDG<>TB~iR3NJ=U>a1BoTr`
EbH7cQVCzHghl#;=HF*@0;pWv0Y^l&hV7C8G-mCimVGZOlGl*Q-P|>`G*&SQUdg4CBolTHlt$gGD0q+S#!ZOSNVux<Jab0<DY#nn
Lt2sF3YI=qQ~eA{jC)sia$X-VAFIBf$OEK9mqn2B613XnbXIY{(nR~1DyE&WFN}^tWlbk+01bdJs1FU?i=mN3MBJz=7EnIZd|=zo
R#sd5gLSY=6m=JLQq<14XED-jG2gPcaBsI8=la07adbQ|<^Tf~kA7^BfdL1x4?GPVo@!ijjk1?0h`PexCH7z|%PJ6Z*=SR<_?}4D
lMHNvoVM0<6#<>CodP!0Z;yO{a9b_Z06p3wNgC#`p*^;m=~n}-K9K^?<mrD5bPNLQ7iWAcmdb)JvNVlf7-)h61$YEILMUInWTqaU
bzEPW+@gC?l_Rkuc|L9FVgGC!N`vCkHjt)P+|<JGN^=@pk322|cY;&`@aHHa>ueM&p?>~ITVVP=pd1&>Qcq=KS{h7Dtog5p;FC7^
#>%s?ZcEENZEdgMuC?HO#M_m#({m-MkXy;th_$;X_7CoPg91Ac*=h>0GsMtNWY5jP8wXV$4_U>mM(Sv*h2KmmM8%=*TEV_8@*#kd
x>^skPbx$$k2`Az$pl%hsgj_E7(p07B3ah-Br>`bzZUqZ3V(}s;PE>sV@V938ey<ygTuuB#%CLB1@=5tp)(3RQj$aNz-6g062+>z
&19Jm8aeEtR|p#)G8OEx882yqw*;<@=A7~bIB*!3nqTUwBKi|BHCtOSuj{SbYrn>x9e~&vFC29GeKtgSiMlHyNI${&6k&Tf4-Nto
_ZK{q3y|VVin^`QMLSOmPBbxEz*f}&Rl*^ytNd|!L%m_G{-liX!L#V!8CS$T3x=H09+_&ju!Irz;e!+R_dAYLFu0Illwc72tA38*
Q6faJ<afBbK`0FDjb5oG&Z(6IiHU~mYMFa(d9%Tl`gn5R<2`jsOCU%6$n~d<F;Q#@Es_pa!-vs)xL~ZAjx|M9G8`;L5Be#HrwYUj
f-CLqI$}n#H5#eFwyfiQNx1%c|NAbY4WiE0$pNh`S0FZ;`E(_VgC~#2f+=~yO9Bx4g&BIVz1MlOP!zXtQaASN<9-&-#7oqfsC3TC
W+i|V`LCu4Gd9FUbr2z*B_sKV%Kw6(ba7@-Yv|96jg-;JEF`7nw$j?MKWv-jj|Z%`S|KfmWv@-~KQx(>!<&-}3N9~HpsIypiU|8}
1y)&4z#+<@{4)ffPB+9rC6niDrPHQ`HLZOHTXEzB-qttI)YdXy(LR7P%BWuYW)b!3IPF9eY}+$9*1=j^Acfp8x;#n&9?)@?Y^pol
^@zv$ol-^|8KK^){8b;+M8BX(Mc@o>35~KhOn6Q~B4CU})4*|%qC=;ZjB6*5HafJe6@_7{W^j#MVfb5FXZ>K7hdR{>*#Ck2W1T`c
!)IfIH62L2Em#INwF`t0YD*ZIECA(zDwtAH0UH|+>z$KQFcyb)&X!stSb_%hwS}F!-JFxWhU$Q2eR`mLeq()Q_rAqHKAKnxE0v&<
;8C6bdYU$HGm~zY2M=u^L-P)Ihr4fa(bcbAcm<-DHNw?MDMLQ@0J#FVdfi!iuzAyZa+$v3wj4w*@bfR)O4D^9?%MaiZLWH+!bDoT
5o~YqNdWFtxDm0-9vf@;bOaA#P~Ca_47{>Wk|c&9Ukm0BW7_V;F&<R{>1fRMM^WC(2}<0nh=T9x{w8;X0Phw9zAiTCKr?0&jnV`#
S^F()m~QqrD?<z^Y1u`gnxt3A3eholC>5|f-A}PvY%=MH?j%)MCCpTdt%%JOcrC#3(VJE$n>7P9gZBcW#T;jYGt3vkuu}okG&eq$
c^OxhQgzsd?$UGvmBINjl>|FLg&o@Ik<)QO^w#Y3Y<<>WEUJouc{HW=gKrm%<_H1$Wj!-MjfL29&TZ*~DVOx|V{7v>dd<D03M+M>
t#IG%{|l9fEQuUBVnMoCCLG73%te-3YV4`)KL<x(nervNb{oVNES<YqJW3frL@`YJ{UD5XyjXl#I$cpCa5aUBef#RDzhk8u*`)wC
S)gz(J_`wS#`OcVlXV$i&!&@6aMz=b@?hVh_omJG2@#kb=N~aztegc|dxkXOltIXK*S<fx+LM5t457@cstOCqrsTe!5W4ccQCnGM
7GwA;eXptO`(>yQT;A)~lFuoYR7+kaN8dSQV7?drK`qt%JM#u*jj@gKJtb05ErXfX;$cBm)$?m(v~#OPi}ha-AjE9H$z_A%IJQRz
KWO<kPNk3B){K#Jk6KwOR$SOEASwB^%I(E`Gzj)G`;{<UwOS_5pqHvmEp@*-k|%Vk!B(Yxn@+jDSh*shF@-_@_T_W%4xq5^>jxAG
LBvp&0#3!IB5uMWOD5Vbpd`}UZB{XQL0g_XZFhoLfj3WOI}#Kh4-#fRX2CrpzwjGbIzQ|LlO9<6a&__wZxesD=s}n%Bzst_P<6c<
haNU(c5EV27%^(q=YW=d)<noY*5vAs?onoA|Li$)rl>L`^;r)>JF{%wJ4>g5m_6R;w9<%cmX3L#{VY<L`A8462FMLGdX4pYZn!u<
G!laCMqwfpw0N?|;>^rmOfOurTeN%bBf=Vy{Xa6YFYS^(ja|*6*caoTgk>awd_irCN^`Scd~!7;oS{eY#thDGh*f?BtV>X^S~76H
Q^#Uw=ZW0_Z?PA42=*toI?sRLyu7DJ#mu->mNMySebH(`CF?#cbUd}3sl84i&T-dSq34@%66G}VK@rt~I&N{oQDmhG)aS|L9mLqk
#e3EsnEJjIEhRJ+9oFClyL}3<#Es<%op%_X{I)idSt^7*=3_yKvwd6^yC4rF|Hxsn-k#jtmQCc5817PRp|p}dIU2IZK2@zW8RUd;
NvzK{KoCznYC;j7*J#aw0d=Q1Xz2~qU*~fI9J@@1O37j_qFZvs^VKsRd9=!{&96LUmq-DfBQr?eQy-5|<m~RqnVSuR_K*jp+8<X8
6Pj!g;vyxmcgS$Ki|T0eZoc1}EHA|5isU*9Ya5~psKjBotXRl17pECfbD7;4U?wFD8P3P;uA%H2c*BB?Qk@PGK<SKChKqhkZNc`5
M%|l94Kf@hHwN#nYS5a^(kl9Voo%VIP7M|(0;v|7*TuI~NIFx@M^hGEsm}4Hm(RSKcu>10E7*;2fk}W?lhX%rs)eAYVna8)wedwJ
J|2F?JTP*2dRQ*c$=L>39LG3Lqnv%}b+?ul+^75K5Oxe+jRiz9IQaZkA40MY5^-XBarQIS@&JelPASyyEsvD))7kqCBTWyJ1fA2O
t?R3@d0!0Gj_u6H;u07vd-KaJF?&)nGshF9q7%RQRcOh*w(?M$Gd4gJ>r@$KyELZONF~J5)0V2XkJzhiP+Gy4i>)f654Cc|EB|pk
MM#4|z<UIQ)X76(coA@0Tb{`|>2n*B_cDC8d(AXbG}7?86W4dW)We+$7%!g=C(wFD2V=cr!xXV`%C5eV6xIOL_fYCL3am;{t)6Yg
2a$!D?PN>XKBlNpw$SXYG4$>h_-}{ziCcAo{+?3en68`HCaBwCipnE0oXNlX^l;P%8O4YpCxKzhLvvm|CZ_p7MBso=lQvy-Wyc31
zp(E8zUegsI<kG-%k`+R|H%FuYY?T+XIARxE3$^0>u0Rq!V18)3S^1}!py%Q{*_X7+McAPNO-t11GsXaYGrH0U^|IZf(IgVXm=QA
ISJ=o0l!9#KEGI2?qon9gnW|v$kgM&H2F|qHD&3mBuEjB=0aH=Xb6C4{J)LKBG>qUGk|}|WZn%*vN~20ZA_ellO_U27F<!s$QZ$4
MaJXdtEbb^k8<9if5gym>U67!tnOybkEK)kFZm}h`ze<vBj5Mxe|f}9Au~5AjUsI2{dB%{wwh9QoILSwup+Zpe*nsA&e_RNe49f8
{+^>j_FzufX{M;H&3w@c6(l;O`lsI76UwKq^ysQTZQQ%mEonJq;$p&SsYNvt9DVejeXSS<p#~Z)Qt3>JC-B_wl%amWg4r3muvUAA
r5bv46lCYi<sKS#u1IZLo*7ZQg1+6gkw({LSM91(@iL-8wp3lur158El41)$aiqdNgtf@#4a0Q9D0h+ZK8ll)zr^T&asaBjl<dnI
(Qh{(7Ff$vGI82~{L5hkFgbwUfis}lSBq?mI<W40d8`Ggszudj5xfGeJHXtY2<62Jj<<}Uq45SbK=m>pnSodL$Uy6cP6zm*>&u8U
g4X5pdlb3IHsWc!>a;Exf})9ilkH_j#nW!n?j3&C##Nf_#_o@sx*o1@QRVeO_9ggI0`lF(=XFT65SuTl4w|%V<2`f%8skVdP?yV)
-+p#a_O#D>(~g%*ZiH}ld#j(&Wn0J1e19Mb5062)qXa+>>U}XRyv-*~L?ydP4p<-xOyQ%;eAb*ZrnKfCEF3x!z)=YB#C)<_ms8YW
TS<68=YI%ppyrxlc!~IBYh(ve9NccF9JD6ubfV8yMEXWP?mKI6vqipL4e~csQ&{(O59A0BDD5W3sPfPi&g_;kTxg~yW?g3I%5>@%
6egW&{b~Q-%urXt!gQx~U5)%-u=t-uq8ULM=J<_*kjWWdlCdrpueBc=kC5OC=8e&;>3+>|xU{Fb^ewQc<1)3M#t|q{YQ>YP`3^kg
pT0ytm4aqiK{KgI;T0M%iolo_NXm8X38PyS37$^3Elga%`0-pej~aiA-8?OUy)D&rFMI%~QNR!K+f(i{1;AWfNF}Eq3EYuE;j<!7
NsMTPPKV2TPZ(^Hy^9>9wCWUgE{jBum<2<oow<aQRJAzk)#&!G@^{oQE08DtJy787d-Wfz0w(_(<MxsqTe_vPT&;7Yk930sqg1I>
@FLPns<CRe4W#da$2&>VCCx5@Zpr(WO(K4Lax<=PIikG^L7!^NI5Z=y44WtmdABJLzBc;}UdLApH26A5UK>j(QdR|s^V9f4NY7wh
VR>10Ue)Q9p?ZmES)bZ+|1JX|3vbtBNJy&@jra9q0vM6JL-u@WSKoomk0D5^-(?sk3D?9RG9P-`muWXVSN;pNO;uIzxYa1;nXqyA
s$n_nT&Ai>_?bOdaST#w3cbrNJoR%?#uH6!;J5^$^Zj|+T=IL&P%P*`+!y!duOs28E2g$lW0BJz%s-|Qj3{BqIb1`U$PCaq*C5Ay
{egJP72{vcqh8SrnsWwnY9;<dD4KnO6DNowE@t5=xZJgjH2U1x-Zy*d<sNiu$+vUGP29-;Qq$mT<eVd%=2CB)R`zHrljA}4#+)e4
Jm!J)-}$|_63Z%Qzck>gAKDzeY8v?}oqzi5LK3{?A~7t~%6-qXrG~-5Tb3cS-M3()sUQ4W=$ac)Rv@b`!&h^FBU5dBaI*HK;sLy{
naL98ha7oo1p^S5DT5QAle&6|!iW>I2bQfvduNvFKY~OgE80sH#u5X<{DiTj=Zl(Wh<9)9r6~?ssW`v1TqGe5yaz;}bYv-_+1@ls
AP>Yl11pj@+!1%4rT2B7C12(G?hZx}f+V0b3xXg1#|+W|VS&RYj5W0>eJwRZfhcV~qh-XrXZp)>Wn{r)A7{pQa4NvO%~h+M$jmOP
t7AY}!E}uf&7{*7wR5YjusG|QnnY<D&d>eDC~FM-5FKm8BcK+o0Ew2K(wt*M9gO{^3xB%B?>R&Rb6#E5vI`T3?fhq4vRfgvJ?FSC
l*Z47z9(j}@W1BRbTj=GvV%$l9dBP_Xmmm?rtqv#t10CsYYilqH>K1DqYbC9O5a<iMVizu_RYt~0VYYblF-&G#hTj8_G%gtuiAwN
HV;(wtga$ODdr{;xt#eLNI|vv|HHloc}AYp`co|>k1I0d#TqpJ{z`)(;)eQ$-R*Yukee0JUMo+Puq<d0B^i&G(!Yc1-hh!mbl%QH
YK%k*`9bS066m}qqolJbmxWWcuyt6!mR)xImGh*>P}>x~mKwHlma{@z&lz`)i9MmJQJ5i)+M~Dxjcmc5Pd?`Iif~<4zt3A`i+kJ#
ErE%BXym%kqUy%VlDrri?n4{S%GyJ+<Td8JkTH(6VVTsXe3}t^`?olR8{P?2KrA-Ba^x|{E-6*CzpCIEeZ3DSZ3*i29{+?kcasKX
6SQ-v(#>$cOLM0vq0fM1{aLxZ;*Ij!`uOG4Oh39L64+EboK83Ua)~34c(pV^B+mh0ss#oFD))T8&zG~T*y`n10ly2ZlJ$ir2p!6<
(0Z`NOf`j%p(`&W1{{YO8dTJke#GrfI8ar~fMw4Zm0!*}P=GJbmH6JfAFHOosXM+D9>pmkyVM-1ZE#k!l9-OpFDtveIq0e~A3d6n
!1_CEcR8orRG^3b^2D=DjgYpwwY66bYd6EOeZewvCHmPzp#Y36n4EZ6b3JPjwi-mB_dm!%y=b@Uh0rE|xB4U@;y_dwQ8AZL+GXf)
1O!g4{>N^qedMK8-rATnwqgIyj$Z8QO9W4?c!Pu#83$)y%duEcg+VQQweV==?^!KSzC=)_UOSj9sH@d!+(ZA~^G^(7^}a=L1bt8l
`aJ7~n3o+^7(Bjqf&iJc&Zr74n63HD0K0zCW?3A9SwJb{%M~nbEMdg4X@L**_u+z<SYEtUHlM>3naq-S!o47=HlSK2P{__U>>~t$
rpgVY{IFt0lwaQqhXJy%^<WLB)v*cUYr9qQM(F*PoEbut$TqP~xS)rx;cpNuUw~<@$?+y79LxaJVO{o*w^^(HOIo-LYaa?}`+n8M
tg-JBIKMbGzc^S=i2cfKHT83z#lp@kNv%?2--8!9e#6Pw1HD$48x6}<lxU?KNOa{Fnq5l*H3=m&#s1%{v#53!H`1*mVz)ZnR>XIA
g0SA{Y>3srBi+~|Xg$mJ>e9~2KL18^o#Y})rZHV1I3}XH;pZG%9kdRcHZ;!QJwN&pd;69uF3=%-`XXeWo$9}`c>~?u0d8qBd5by_
J!u{%fWv40p=fppAQPx4;Ph77>Uf(t+rkM)A>g`mBz$Fz*iJOvOdA6uyM!5ked?hBegQOYY~)@8np`=0g=Qw&hpC%9P=p;gSC9Ce
%4vQKK=+0LDSdIbuOs;KhF9X(4K_$dFXRP4jihrZ9Z09ckHi-Kdtwl^5o5E9l9?W+vlq>{f|yeVZDVpM)aJ&*cjLilC9AwZLCDK8
@IOm*;2f(!A}WoCHIvw)PzV2z$1ETDl0HDl@9Sj9b2F3~gtdPZ2Sl_L*T8nN|2F6x@G2C1ioak61NZb)wGUuT6zN)S<da0?14fDZ
SxX2z)^?j{)k|xzHux2%bYOS|@?cA^Qv~N>!bXgQw0GQBxX;sOF({m<P5N4b9}yPZDJ;@+A&Wz3Wua#e=JWL>nt}P6@3eN{4fB+!
2XHAQJyQ1+Hnk~Qlo^bREKN_u`|Q^>()VLnrENxsEpN6{D`R{ZGb*rS*`6AJhoLXEbVsV_1Jv$o{6{pIht17;EmA`|io3LDn_S^z
6E-i2gVu2a;tZ7Blh*gyMPu3m6?_;yB>R0ezIF!iVziGSzFD3QI1+B3E^rXUN90Z_u!t4FhyN!2ar~$sM+NBnHP{8CCNlSwmF+$_
1#Wz`@IlJIj&x#H;Ed%97P3K4dRapbcPHz7A}eI_oR$(bvI~q&3}V>k|B|DHY-k0d$qp4OC%Zd8d~OAR0>m}^%D3>&I?*uQbesWU
bbC9h57FXnniztTqb!-TB%W3#&EYqyA--Q2*fmAi#%tKwlVZQZe37Si#M1rU&~QhZ?TZhNUxJ@X*$mt4nfvdF8_2cahmSzBuQPSf
FOIuYBUQW_SE9K=(uUGNC8#st_<&V%N8$FiCo%5INh}Bw<S`uFYbiJeAXpSpU-yjboCBr1S?qOvMHf`TJ3dYBh8gcs#c<(2woLxE
#|(usdBFWW<NTVDQr(AF_QB~XQxEp1pS-zM_%!)`cr{2GYKMpTe4|8wxKCbvajMXvZcmEhS*{3)W3DFf2Lz`J^u)WlqwK>g52{<Y
82fL4Z83tD;Q&Ua`3mqip*DmvqQ4k00)J*2X=AtI8v60{=hDlJcVEvA-dqWLZei3+wbr}^YbBc8FqM#n6D4t{iIQ9B2FS#3#GJxJ
<uDSY^YFU}Jkb>F6<&UL%sM<!$Di1k0zoncT;@|IJM&lT(i?R4K3m!!rEUG}11vN&&7R*bt};9Trlc-N6Ag>x{Mj5Ge9r@~eUBbO
g8m{d&K#w<SF~3+@YJJ!@7TVj){c(0SiaSz(vfF{<|e&R5A~`TM&75*fAL!`7Uwcey3GVEUX#1_nsuE7E<)tef`}6d3~rA~YFc9s
H#qW+DuC0=*4O%-^)ZUhOcG1t_#&ssw(f)@I0*@4c(C%ltvjhHAvnI8pj?7ct^s5bqOgb~MI!%9ix=3`eimjCIYrE~pJjaEn1E~@
JYynBFKeiGLEEAokE9w_Ry)QLDrzUxC35HtU^-ij8{>Tlgg5<6FtUu#q%b}&!PPdv$_jK!Yz~VG`5i19P@n=r`YJveZ|l7~*VKlV
;#55U)1Ll3G~v!WlI@A4@d$Es+YyS^5!(mj<3)D=dNN=)+RMKNs^(G6%OMKoY(h`H`EB#(I-UvKfEb(=i{dB+!}s1ku74A&&gp#I
<D?*5H6Y#StnTgKprPJL&d?5B(yC)%tj0hM^9pNTtO6NA)v={rWX`}FcRxT{)g`#B52j~KF{+07vz!XVaP+`;n=PYsj%*Po`)%b`
qLp#sgbLTVCo>2!x?K%>iD@~X2ofUBJF~WT4`sV7)mKRhcDl*aa^`YFI+=y8*%NeO^d4z!rlrT(HowBVMSa!aXr-4smqu6{8&s1n
L8!_svY&Bk2rqN%{n$9<`nP2U_igxdg;WeP35f4Dy!_Hf&^(fc;ZAUfl#mxktNRMyQqi!5p)`M&#|9)ojtBAB#{xE+mg_~alvthh
D*};4C=rx<sJCvsM<dseio?|z6v-Oemk`WQVKZe7ipgB6?S>x{Y;CW**BioBfXg=ib*WdkS0-KRH@6i*J#o8mJFtDN`X?*Dzc{e<
HYBGG2|wbx0l2kh=Iw#ST6YYmWgVFRUuFPdum{Ag;<3y_Q%u*HWL6hP%GMiDQ&&1<+M;Z>cU`kv96?+E_^t}6R@CW{LPKZVFM*#x
R9TqNWVL4qh7`S?yKhnKwd;i~wI1mik(6DpFL*b_yq;eP9b+CzW3tPUGSAWwK`H&-GYiBva1d5R7P1BDverlAX9~0X^WfsO-rLSC
O+<q&(DQONM3mPC2C)Mq`K#>qC{h}%n*uM$$Rryj@SQ36wXT4=+O21Ai%-Ayu264lsi^;S+9GH;$SY<CDNe1Aw-z9>UOUs6y4aH9
8(R+^^Lo(ZLsAH5r%_J7MJ{^su7ZRhPX-Mk>$J{)@$>qIO@xsIy<Zsp@6FDn<&6gqNRsVLyN+aetlM-%MN^HI5j_SF$JGq+FSidS
oJuG)&I?#jBOFbT)XEhKc2e!Kpd<ePjciMkDH=;Z&bf#BhwK1}c#c0HGh-yvqmB#UcR+a$K|j*0a>gG6DU$c1Noja3jBJo%25+Z(
>8S1qJ9-jZEC5ZGfw2S8NzO#dg&CFSgCdG^{_6yE{CTbwixFrJKyl+!YoPr-Yc9p!%Cl%8laY51l1YE;bjI2T5GzTdW7PFF?W`-)
xPQ2G!NKDGDdAm7Y$1Rbu)wvtpuE^sbl@8a%p=D(<GTA8w46;x_-qE>Z8?pop0B!bjOL26&ACh%Foeo^la%w2ka2=t0xJ-dz&BzG
rWTu!FF_P&XCGIB5nRi}J02~X%U~~;Sf>O?&dzk==MCdg&y`j~{zVBW&r)lCfTN=%ZF&w^82XD)BvS^bD}44aF>++pJkKQp0ow^n
(Axh_R?`Iv|7HOZsElz?tMtSeh46VO<Jjmoo?~I9#>W1+c4gmd33%EmT|`!WIj;Cw(U;(Xtbn#`68lXe+7Vf~)9jGqwvc&p*}tH5
o4|j0+>@nHPF8P<4T7ADkBk4daJSAD;NJn^olh-5ZgF9%1k*hJffmm^*SQ&}|MYC0fMQ_S*mp9say|X)n?~xCwrMO{E^los8N<rg
WzkcX*;a;70OJ7wKoll!lWb$KHtZkne@bMqA4mS*SM#SH0R-tJ<9=f#K1SqKcLNfDTD19UUR`H<Wshkls)D;N?6xhL{PP4Mkl(*U
_~@i^Bkfqk>g^ddUA0@EsjZ&cJ@)vm+_j6H44nZQKc}A6hM<{Nj^7(6d+8bNPXv@f@%%2Vb&|*hecteWVWnB-Iyq|h<u`@zJvhl_
y*sg=)r4go(0S$_9H<=jf?{~8zLqk~4s%aFO({}}w0ei=qM-}{=;BC}ZP2N6=COA<z8z}axZh}I^Jl6m+1C;9qRUx61<TP1FH<@A
aDbNfz2^jLj-GR95VRRtaJ(k%-sW(h(GQc@Ul?imhNp4msEP27pU7Bu7nIszsA?Z~Oe=$GXPI$wf*}gSxEB0|47=8WZa(!IsR}LY
4mnDj+QZmu$({Cp)}r0#jAa*m3HrtyhgVXrKV6@*lghzDS^#QafS&C6Apsh-tCQ$l(V9|lQbCw=FNfHYei91Nxp(wNeDy7Ss^~NL
*N{GFfYuKuq*ep^{oYYZnXF`E9^n~9JG6cJjX2B~vavRaoK@RV5AjDi1f;iDkO&II1Y)ZIaZ7((oe9V33SaL=BsZ$+cIdY5tthL9
?&Rji=20jDr-@~r8W0bxVYOQ=rv>iK!9tA6;$ml$K6oQHu45=c?=h|8G!h6Xj2)G&t&D~g)1}<XL>nhzk;K?nZ&_qOtpa#D(^t|9
q`Chc5s1Mh^jG@<RKMQtOReejIvLUG<+p(M(}+0cQa4(b(RY_jUsPpoabU1lNA=v{`FB#w<<mFTl4MCH>=D!q{Q=z$NZ&{UVN#Pc
giAS1$ye05YnXJsPeTT|^o!nGwfRw*$7)+SpR^77POl`J^H%v?fYLmh_xZ6E`p~aL!RRzxB#qo~y5yOR#)z_U4EK7E5d$Taa>|H*
Jvq#fFCQ_1wX8Q8DlE4y9HAmLP%%gvSXNo}3Y^NdpGQQtZZ9>ukQl#tf)J2Ak|T9)aQ(j=2TJM9Gn`_T!#pyrP(*!0J^G)sg1($<
C!n_rIC~$~JFmg8#Z<A%G`XW0Zss&(d#L<+Vv{SSCPoiL2VQt`^-<!GjoDz6OTqR=hRRTm)k@$yTFn!oW@+=$@Bty@AB;*ac2Y3(
NAOmYhirgFcU~>b(M^|%;9$H|FNxj4iW@|Q{&5O}c(*?2SrciM$M{z5_D6hT@s6Z*2T00rpUy(yynomOTUF(-YdQ(<@UyG!wj};G
S7id=OR`VQm%VAtG5AKrA&^$>p(x_FQ{IMeCXE#SD`XR4;VLLuo-f(EO=NYJ^vKgNHmxO>(be&HMm=+S;R}1hEGJHrs-a(C9kaDD
Oa*Egx9n0ZJ|3%KhA3)G(kJ+M@Oz&>d>Ox(aO%KEOV78L6jPmy#Nvxtm~7ql+G;d=n2|o)P&Xeig?lep()EavH$Gb+EO0^FwI;3V
rMn%xt4o+~!(sgPntr`@bA?(%iegmtrmn9xl>}VM0BEK(RMY+?BtX2KU&540%grmTh`p9ZmapDfnr$QOzIsPQJH$81TUu_<XJkb@
R9{5j9i=j+am!w2f`_{pN+u`Z>1^@)hnGO1E`4l`ktqTKMIV%&0GvrI9&=+Q3`Kt+gBlF=8CM)MQ0{ugA6rg|%kdVAVTGbgxv57N
v95rHp4Q~JEqY{h{SLdks9Ds}+9Y^TjK7*0J<GfN<kYejrrBELB+vP!jIDM0!K{Lwf!bBO$pL@hVuRJDJy2k-5$J~##eA5w(k>Gp
6q`!%mJUXL3-GKm)0ijjVsMY!3L&6Caf-&bzO#|klC=inmh&PSJcrjb^Mq#VPpR$<!RP4Y*^1C=wp7+}DTp@8($dS$#xqd;opGX*
USa+8Ceg9*8l|zZ!0yl5-3CF5o-O12FunlG_*+@rM&P|g@|))^1EqYCn%RHSD@RfealMJ8f&NHrX`P4Ah&aiWb(>}IfI5G(sRW0+
#Mv(4=)kR8huy<8`@fFCJzpMtpp8yT-ch85*fLvdRt+sc_&=miKSef7?SOdGrpWj(#(%gu7qVVh+05h8`!L#~7E227AZXEr<`&zx
+DF78h+tE78%9kwEBqHs!kebC*V+!8{?dcoP9DaVr6umo!ghSs-6BQYfReIHYvV87K35~rbC}@+sQyo~#9N%$uuqnjJ;`@6<Ytlt
FHD;=;@PFZd@3|<wBGb%3?jF++-zx8UX@B8U{x>l+?U$&8N&eq>x|IxaeJh_-2X<y;7m#z-=;w0j&DqgRqc-?n63;F8n{px_;6s=
%dNd1$g=z+EIy7QtQ9GzYuU7Pl4R=CV0w<Gp@p4ZcZtDh)Gz&}g-ET$sDAMVRKWRr&I;8SN6qraIm1UCSsknStLKmMojR<EQs#r|
5(EFkqy?NsBj)OT^tjqOACh0sKL}wXI0A#vq<SGNYgD6VF?UrWM7mu}OH1zg-qV{#0AlgF?q1lAB2T_D!fC9?>iiGNC%r87$O6`h
wtnW8crZ#Ljj4W7@*Rx6@wxk<QNohhljmS5h&Q_xVOS~wKsj*jp3V_0q}%RK;H|iWPKN19DZnGX0mi2n?oWQ`y6Co)^;|F!s8aZ>
4QbyTHTpw=lxf;5UOL?I%3UHzj}r^ZMk|HRvUWXELDjXW`EMZMx7}dx2&<3zr?&^qzhE_;2J!U<PwsjjyAe9GfOKsw74ms`b{YJR
H&&KJtweZ0h^2gwcusH}zHVoqam1rgqXIh4Ep!zr10J6=gvk0RL*P!H$$w<{=-pNJQwPdJ0lfa)iKc_6=LEE27B&rH*&TX_=|A4a
rFxzK(Qd?W)bkK0V0Gq%N~2?GwF<q(+9=eR^<BaqvmY0KdUQ)tcAfb(5%+-LKy)sob{T2mrUeiBOIGk5CU~{o;jVks==*Ee8PC*`
G5wZcqf@|2ZJJkmN{1UnQNu;(5rhprLld&j2KyAAYC{Nx>B^u&YAMzKjk3*<W`SZ0E>g><c(W3l39H-_jM#rJ!<**oZF0L8!7hgh
Z_Z3-^5b=QuJqj+H3Hi)<ii4%SbL}L=xXa_fib#JaR&w_<RQMDZUlBOkm@oJK<ug_=wzNBLe^{oPnqT*#!I?!??Ob9+XJBIti~cR
UT`|}?)ft+nE3z*n2_`2Pu)PeZMwBSaB&+ev@j@M%-|jZ&UUIo_yrh{F?Jb=8RG(PuwQ)%;D^BdxIv`;LC-%IpDUf<y}3)2D`C)m
d3$<f*YYsCXe=Y+KcLwFnDH~BYyqbcDs%;g(5W(I5C{<3CKOMeo0tZK_uH?5cFofigD|j*!B+DE^jDt3HZ<sP8VEWX7NO0fZZ;V(
z5qux5=wO>9yVb9tWIzKyt^tH*+@<tUU{OI;X$PFh%MPS5k-zWHp@{>a`5)(GaksB@7#&W#(t)4P$!P%Sc`_ia?8@$2B-a(aeEg=
reqz&vk2h)A-!Qh>&S4ug4clHL)4FcSY1U0xNHVqa38yqvRPkcVV)PZ-E5bB(W?xER0c49FVYwWw2D)Oj3t>iJ*{n>J*RH+g9~+U
JOe>6t<J1=NcJucK21?u<bOHG%t9ss^?04J@-?Z4nx0S*StcCL8^ab+qMMr5aRYBOnxwH6n$DlFTm<pWu)a}mSS?58u#G`5nv>!r
e5Y%t1bSzA(%7PgT1`T@C5?DYG%_%5tE0DQ?9;gBG(I<-w)d`uT*^o|H`n`G$q=#O>4Qk~u<XYtlypcU2N0j*_=A0)3k_0VU6Us^
0eh|SuK!^gWG~Sm@5;(5DwAMu+5hh$2TTRvtZc<LX^6JpXwoOrBGpdPXwM<4Ni1K)VKV9xKVprs-4(0La4*1pcmX&y@Ga9%7-XpN
cpf*dFQD+OJ<-#V4Gy~a36ENV)G~ZVs+9>kVi@uU+if^?eB(xy!03doaZcZ*aHFF1C?(>@D3j(R?EDMsqMbTAU)UXZWx>2ys0gqL
#Wz4`{xW<kId_FF2DCD5UA#!Rz<KVinQ_>?&!=Y=Ap3&50YNQswQ!8%*E4h*Fo}a{EK8Al?I)XYU7POCFKwvo8vP{g?ITb(CsxTo
WA*ry03aJtzz(KRqYI%ByPeXSWpu<Q8k=H*^0+rJ7er`nwDZ=whdFXe&uQk;-9k86r%taB#hCQW-50ABK7H5amxC(Fg8F6JPdX0@
J1;lMF8BaQWY_4Nk?Ee>4dI)Dy9g*5s7^tR%PZCr7&||!ttr8Cb)+et2jB<Gy)`rWmUd4hPA%8F1!X?XbHr1Xy1lzlO#r)CU2{Y1
&$X5sMxK{I&`&kyKNb}#<#z$bDK_;rPgh=IOEW0L-+gVe2&JyU_z<f8qop&@vzw*&q%D$bpl&<zx)89qYFEp`3!JtXt*>BQhTt_6
VH(gkIEu1mj0I@+XXqx_(1hxIN`6UDi#)mbY;N<k*019<?&Hc>9h7_`%}SVzXbgxmm-OvC|FTk{^C|Y5uh7$k9Ta}#@10~dMZzhg
twA5u4?=FIXU%>ZHV*T!9=j!?8r#|URdQH3J9x-a9hZsH`h30i&G|$T2<EUp^BN#^3NL_}t`woK>&pm8j}u~l^fo1as>zb8AhMr`
w2oJDLloy8hWvi64KB%8!QMRjP5Tw?0fm*UZv7izQn^TKnbst#c2r7Fk{n~3AcL?vK<R{k%G`ZDd&n+HL8IaCq9~olL5%+J=7yR1
!)(<@pQyGHn3pV-(VdF|=*8BDq=e{tZTPyWJH%Th;uv2>H<ZO@Q94Oc2~#35X|bwODY?8ZjrdVbY<oWxczYJS-6BwYU&;9Uq#_t4
>CckUYfG)~0E3G;mb6N{{7+_|UB@)(m*H{(<4k62bM{;s6|U2N!t{B9OR$FIT|7V<HOmew9N-=<^Z@dDYSFQ3Ft6^%a8Rf*WG<l4
wT0^xNCj5Y9WPT(OW~r~r=#@xi-cA<@M|@|PY<;y(${<#G>cAxrEj%5Ju+HP)IBD$yh~=eBcO9BCSl_?y)>-N1iuibC*^ILI&2G{
Q#ise+UV{-iJLI`y+XF{afYf<LCty?XwVsX%a`%(BS-;DwUT5-JKATneQM};%yy>6g@nmrvtJEn*{lMe>)=@()-8p?lgRql;k7}w
(uc=Yq&1K6?(0%YYKbdar<4zx4N<Ws;AsVlAYo&(LU$(0?6FyWWlv1;)+c#a(_Ig0f>W^4wwZd<A`X=p9m{Qf7&Pje%$$d-g8aQD
>#laLNwI6<+2jip<JllIF}JUE9>!UfZsYE*3R?Ec-pu0zgtRmc61Yn?fAsabEk@A*9V`upj4+;<!ngxUt86}d1j^s1YGtyNpEjxk
8wHF;9Xhv1SQKZov-?pu2R6<dbb`Kq7?@SRTf+PiAp!sZ$7$^WU*i&400E!M0-TTt1`ArPvBYQl0ssI200dcD
"""

HOST8 = ast.literal_eval(
    unpack(b"""
{Wp48S^xk9=GL@E0stWa761SMbT8$j;0DqF_+0=kiUR`Npp6-Kb!$4oPD#8OJYNaCYINML8e{@tt3h?qSyL~`(F<8b5(@jWu&uAu
_MU2R$;vxhgC60|ugoTwo&|Vp`fPX7Wz$!sA4DuIhvd)nXN<S3HFji7eXZ;vQW$(KnOP(PShh%#!!>1=fZ97}jETWJ&H-VUEKH*%
r{}&W{|~x>IkxwtiCeAbdUT#a(-Q`l<2{rXTW70Vj}%TXpVqZZdlqh5a;^?!qNzTcxd&-r3Tot-)h5A8R`$TL{zN2a+TiF(-{|e7
5Q5|Qw~Uir+>9e=9d!7Oou*`fNA41qoc<UpkAJ1HMVU+{=cxbya|$ARC`u3r00EQ&(+vOs%vM_ivBYQl0ssI200dcD
""").decode("ascii")
)

HOST9 = ast.literal_eval(
    unpack(b"""
{Wp48S^xk9=GL@E0stWa761SMbT8$j;6$Va%Uu91iUT6tpp6-Kb!_?xduhGKh}e-wf^ET)l?!VkPO+3ZQlkGAk52y#nTuMfa1&0i
k{jv=VzoS(Z27kd8>Q5r{y*ksEg<3%e!wiLil6=eOVMJ`WxKMWSGu_a&f=eghKa<&ZKXNBLYG!+(0q=L0E1H(?ToZS%z@uQ$jK`R
2+9m%gdJJ}a=sdP%)+jMuaIDNbhZQhB2N^qE1cPfKG?_D(Z`C?rLb@mX@_4Bzj*@BV_qnN5ce7P#9J%c=PHc&R)=|3qFQpbqTi3l
X38n!=x1!M%8SY~F+L>IEFPoqs44*vX^!ZVC1)ngL1ok57sl{ADUqp^^hJOy+<{Tj7p}^!7RSg+qX=hY%5oN8ry&|qyjKFrRBM2o
;!cqwD679rIPlcXU8;&-EQ{2)IDWXa3u@lH3x6b&y|mdVNnC)Czm-<~7K4K0WtsO`&E&H$xY4K+urM=vc1FB5Hho4x`<WO*dN4Qp
9!lD!qIo}xM%P^dUxYkD*QcbP1x0hEPQ=!DU|@ySj(~`!4ORGdx|3`a=CWo9%tKM~{xr1Gg-q4(HkXuRM<(Z|pW4Vd8=8n<_JV$f
|6msvOwRWUZExB0*5=75v4gb3I3v)+3$>^wjIogx-I8m!F!FD0s?9T0lgZJ_`u?Lc<r!$zBN8uQP}!e0BaEQ1$sn$a0C8|NOy~gQ
E5ecNdStYFR~!TEMka|%9P*s-Q#+K1ek~EK9}}>`*w_7wG?A@eo1j_2v>qdQ!R~19xWG%|rQW>ypWqwXYbk)UaS#aSQeq+wKR#%?
cjBSGA(^yCr{1UTm=%jN-hxOq5q%UMp)c{`oS91*`6v{nhORI%+9D-Azp?VKY9G|gvxZKic?H69{_i-?c~TndheG5eX}$b3g5{BT
%-j46K$jvE$P$ZWhjlmn%hzcGmpz&poaJXsE&{o%6Nc(kf8!AQkt^W8F9Rg*Y_uoZ<Yc~H^23p`w6@js2$HBQ*lkCEIMqyZ>hHzf
QxPut9H)g2AhP3FD=H!!z#?m#!L~q7>J+{|@h@A3j2xZR_DJM@j)h4Dxt{L-g9+Lm_g&M^aB5iRzg`U1#;_y~Czq}y@!>obc8-D^
!DHELQ2cD)CrsZR&cS6~*Ugtq(;@NjcW_S$%cb}5a7sGSu~ZxSW8#r0*8l}xlg9r?s}tTH?x)FaH2HdXr4t6?$-88v_D35$A(r{H
w;XQXHkdc273&{=t7Ty!|6<{o-2D=>(d3`sF@VK@rCS>&)dTXJM2L~NRr-UCVo)UZw&u*LthC<t*e{V@<doNjV>&Oi>T5ZDy~ceO
gn)L65K$H;U!nX7sGid*tfHQl)`2Izj0@brpR}n~c{W=flk#GBAy&W@T+$!MVbIj?(mnl1vkcF4qD6iw_&!F9y0528W{K}aDIac{
FgZ{_wiMwPiYq)4zmU@OhzCA))Wv<1bB|L8P&97#Eyg=!%ncG}7%iZR8GGwTX91sez?J&iN*JLz-8Oi|zh6%C_S(>FRcIH<n>l%$
V^IrTl<&l~d?RLJ|1)gq7xVo8sKWqX7oDo5{g0a~Q+oL{1B`gJBq)fg3d_*S_#xyY!@wce&}5I#W>vabx&1m!@OWQ*i)y#{tj;wD
RS%ETbaLI|rvO-=X;UOpk?C?PvRa9&GGh^4OK&f8@2I1;|Ev{y@<lDknaHvry&?NyL;5R67Ai5>cNaS5i3&od2s`4<P@}>JY!TH@
GEATR-6v%Dx#@flhI{qpQ^<bpDflcH)E4OipJJx%AtC5;_nX}@vW`VGu0ow2I?thp@_JPia-~nPH&}Sn7zp}4!{PMdsl+3AO<+Lt
sr=`8vCmH}*XLZ($_Tlxy?vD<`xrdQUoI7DVpJpq)2cw5#|?B7c1$SL89H)$(itxOLqq#?N6!O#l_O%hTn5mS(#R_rlDYr@<J_rI
vP9hS00HL<rHKImk2a1nvBYQl0ssI200dcD
""").decode("ascii")
)

HEAW_CERT = ast.literal_eval(
    unpack(b"""
{Wp48S^xk9=GL@E0stWa761SMbT8$j;3_NzRb2oS7Qq-W76QR^mw)?dY{{Mp-rIQ7bVta{T`M-IyRX%@ppAFDE1*aDWkDxZ;kOf!
x}On^X)Qif4;4_M_44fL;(|`>-tt<KZ4YeREAArRcz&i(rz<_xe#mmb^+AFTfdIBO&wcyczj2FWyGCtwIh5i+sVgWgCp6o>a-YF9
b@-i68<#ACe?eK<n)veyFcdt(%PIveg9&=D+kC$pD)93XM3JXDMCFIJB2F<DKwgm#MEV>lnlAk@FnGZ``)KotLj?vcPq3YRry?eu
M!QEVCqvD{dCiI)MYN-H0$;8gu({*4Ob=1Ge3x^dR+c5ds~ew?MJB##YOe8y-H>@EKU7OwV#`rIxU#+h(Gm0w$*oBzntKoQQCZ3{
OFx#SNgWK7*V#??b8@~ZCYwfq&r#8A&J}(yYU~&x_`T~MnX>$BuB5FWXdi#iQ)sM@L}qg<*^rG=4{gfdJhXM9EqgeBn&5oMn)hR-
TCM(B@}a1;%vI%re<I2Blv`mvIs&`iDnk@6M&eZri=(f}v{BX+UA=mw8$*uCiG!>d4lz#c9Lxz3Jo-X4E;v1vhW`(vtg8h{@Bk9i
0~&RK2NtT=3U0e6%#!$QQsNS)1MUk_OVzN%L8ReQ?w`zhnvFnf$@=SB)uQg7S%47V*oa!xNFQ&=0l|%Yr`&kzp9CI{iSGIVU%Gr5
yrWC&k;F~cLmYjq)BCe-?s8dN<wK69k|0(FS?*6$st7Fh0UF^VKUX<M-dGrj$9cBRN!<ppo3F*552sv&bu{_b-J6w|xA(gZ4f{5C
kjE2VzUHFChX2kQ&;%0oyt-mF7c$HNsR(0<l<c0iC;6pfoi2MYQ4rZO%v50#T|+YSLt?1Inb^2)09XX{<X_2eY{Q^4q=x)4(gy^-
`j7wp=s`5*(TR4_mvB?a8Pq0XrL8?1EniJLQ?dD3`lxyiP~G6A7jXif1)zubwNTC_6O|8|C=NB(RbhCDmNxa(poLKNLgs6>m8jyD
-QR0gA8ganZ6b?|9qo^?u5&^M5jKG(VW7SKVpZ4?bmwKEct*mTt;Y1sHl9Bn+}vjPbp8P|b?%6$Ui#HTG@yJsSqzvKCSd9guED{G
P>7K#sZMfyBUTFWQUU_O8fCtW*Olb#OhtE#Hy9KeYZE@R$4)_<^q(-?eX&SG+N9VVYL}G~Fa>z^NdoL5&AL`E+7S|qY_POfqD%Hd
>Ln)K4Z66VW!*^F*M*3-Y?Pi!Qzcna>2gP6zUrjl!c^0ss2D`wj^V;9P4O#b(Fp9viS0+vMs|Kf+}I<hh4D`eL<qh9T>|r&Ts&Q|
6dtKfdrL_XAX}?M7uXir-0>#V=61LTl+UcROl?4Dh_lllX=R@iFgh?Pl#zohTTNiY(;=p!U^)z(kuYzOE73r{74xYR$fw>Oj4|cS
<lT;nyeZ0)itB(luER*D)99L!f<Be*9Y-B2Nfn7Q83*UZ(854J^?)R-hEyN~b;|}%B~V{2<Pvg*J~1ggAD&D`_STuKsyvqXO^bc!
H(sbwPqluO{%1Do4vDZ(g@<xS3DXbkp5?E>@<B0FlOQJf(YI;kkTP2opw4eL6&jH2Cez`O$3Uh1aRw7kU43c`LOH8HQ(7fIS!WE5
Ow!FH>CwiI7cZVcz&oKy81;m!Z!o@MZoMhQBHnab1P&YasexT&1BBKcXUL$kFzKc^{-Blf0)}#_-2V<Ji(Q|hBt6zbKn&#!ym3PS
Ff@`Pu`<=h8C}o=9GB`JPFfB?StYnmTQT^Q@zZrv#Xe~JDHBAEd~e3aJQiqO&)d%Uzu=W%&Z5qKSv7d&JW}yn9QZWhTqw0em<g)H
)fg71JRGqgC5c&g2p?D0_<C&lq{&D7ae`kiLXBM!&n01DGHv73(erf-Af;qb8L1c~$1$teH*+5Kc;bd*h1!xOe?QoWm8Yq28g9Gw
2S!g;$B+41dNyC$W7{+(!>nP3i2{a>14XqhzAM{Egxx^320wfYTvg`HNjN`BO~vK?V^rS(x5hjSFuTu%M+h0iZ$>MK{J&2e1Q0_i
$)DE@F<HkgZLKTZX`A@h%5m#oOYk8??|p6`^~NR?4hKGHq8JVC29`CjjfiQtH55W100000wBj4A!Xq}o00Hp~tyBO2)U@9WvBYQl
0ssI200dcD
""").decode("ascii")
)

HEAW_GOOD = ast.literal_eval(
    unpack(b"""
{Wp48S^xk9=GL@E0stWa761SMbT8$j;6m>QDO~_PiUI=Mpvw<rh}U${-xH{Xl`Y^j^{7!Orn%8UoKmK(9C`b1we%Tq2U)rVfc6=3
h*6kb6sc!hsCc_~{qJo?UB~l~BkH0C1wjoxum`C|AG}y6O0k2r)s;0Ffd%`NVDI~7h){;QJYYaoL%_VkS?dIrsW3g)BGa%E6S}_T
z1v+A2*gZ@@Xbml)6YHGyVDx#1Nc-=h}SSElUVt~^$e8(2GwH4D6$}E5B7N*+nMOoK(q3|fsuzKT+{*&lo!yiF-8fCO3{~k^558f
;LkElTA`^tjl^Ychm=Bi4=%*-l+8hI@?vyFaxpn&&wl3!$kC0YTIIFkF@LvsvCs9rxeZN|Vv0Lp9cS+ODz=FC`N0c$ftig4Q8`eR
FYug_&dABs?35TX3u|OVYZi#XuC$r?Uhr}acRf4h>jHwREGTh7cgC?K)P}K711X){8u29ZD77WHRke|JFYhzyNb|JW562%J7fJCn
G`v4{+PY|U5d5@?!-Z!7N-_QRt8v<QE~u8;xch3uD~EG<$RlGv5fyKSUx!|a5Xq#pe(HounV5p%IO`6^<LDSoQ+o78xTGb)Cvks|
py04CSSf+l9e^{5GUj4I%wLvI(<V><WDiU&RA_)yLMstcAWhqtn2UQF%Ks)M?Hi>cv2meYwMgjd@#~cLInUa{1N~`#OIPG(Y74V1
yQOH0GNt~vp#*Za-|wAxnBgkl_<Yx*Slum2jt%bk6Z~qxleYpq7`r{hXAqa_QWteu!O<`jm!)_`#H6q8<f^$BSLzqT#KpEJAASyN
))3qx6Qt)U-oSI`HN4%EsSk#pG?iY@SS%Q0r>#0KpS9HczqLMx3k2SY+>cWQDSWZApX0pEFvYIL!jC;8s2X#%R&LMuvj!DG;|c1e
@g4d7h6&c#rOZffEY&~pW`ymy+_{q=nos>v&oO(%YNh|jyU7?$TF`OlTt?(<erEu8_Z}$Id<`QyVQ||fu2mOxU44rVM-9gMqEndM
St^<@xN?5Ex%KGf2NBGZt?v6qvBld_5$IB8td`Ro-!OYYZsqO_ausX5Gqh2Bef5;>!fY$4v{X5NtdSVHNV&D-y@#1oJOqa=P!F6B
0~!tU-N#2xle;zrYklTB)2&d&c!U!Y$RyPIwwRf?8U!x5lMIyF#{NXM<7K<dfmd~#&baL^D_PjdO*5d@)MLV@_$ybe>P=h@lDmy$
)&PJwnvJ$m4r6yUzUoO`-0yQ%wr+(6E;8|-#&f*-M4PECMTKiCiz8pBx`Wm3Sru12O7Il7Wo;#xLbWaL#a$`2!sfNc1HC5WLcFMk
`ZO2SKAb)dE2&TJU?nN~1o0EO#*@oZ5)ZQ!PsvO>;hr~rj-ow9H03pvt^v_veVlFw>q!^6IUsu#6BCsJlk+(18|Z=mEQ^0Z80BN{
Iaf_)_Wv&@i1$~nzglrM5&tI=1CN^8ELG<uKPO`Nr{W-rhV%YXvRyVJ{93sNkKL(8c~Ko#L0`|&Yt-&AU)!^+xbta<)Ls|rtkDbF
&__1MWnMfi;6iAIkn*1l=o;%`HZA%sn7Hs!;NX-SyiPd7B#<xi&{`kPt}PYPWmOe^Ptyc>PI{$i8-E1SF?tk)P+GtCsm&FV3@^!Q
gax=8-Led64`(A;GP{lq90Oh^OSBXmj4%f}SBEB0pU1N$cMJx{<eyqL;C+pUjSOh=+Uy&#zmuzV2^F24T*-RAwdDxco`H|v<fqE1
rWRCkzv(I?JA<9%vt*cyL&RZ(iiIMYBaJkn&3Mi-%Iey~cr$YiapEYYGz}0R9)Y6Eo%1it^4s^i3^DsxAbi_BkML^W?faByYB8jC
2n1;$VCaC6bXcTc;jQ3Y<cP}6Y)c97+&bqM>9h7xFk%wAczU+|jZ`{U!QdH0V4zwme+-%Mc}$D_yvYoKkPs+>GcR1wWTDIm5#q3g
1uY-11CU*JDj_kW9kNebgHNm$KmmycF3oVqN2J4_W*AgIiX}mt7J<lIuPW7z02fC)#U|6B+3lMsSqbgwFDoU9&<ywfdcXaow)`f&
mUe2}b-gz09xsa5%^z7g2=auHxn{ft*u?z=n86YYy=(jT3UwI?Me5EkeNF68vIiV*5_s{e!y`wScI+0pTT-ahRt74xcRO<9V%6Rg
grCXS6BI}z=sJ8IzL6Lq{GC)P_=2i7-6@k>Ty$9Kh$#g#;#wEa9%SnpuGJwdK}+3(dzia6|9iwIB|pa<M-dYBr1K11y9(%E@XPeh
2xKB~1)o=>0Ot!{)zR{N71DdfcZkHCi4N(*Na3uCkrNM7>ga~`#v*<r2pp<DiL*)q(|wJNMbqL`_N9mqxhW<CHDVZ*h@FLBpt1`u
deT`(*`@57W#xO+d@_X#0Taws9<a^;00000{+iUkWL%T-00G4g@Pz>YHXFl5vBYQl0ssI200dcD
""").decode("ascii")
)

GRAPH_BENCH = ast.literal_eval(
    unpack(b"""
{Wp48S^xk9=GL@E0stWa761SMbT8$j;0D0~d|d!7iU8!Ytd;_N<v`?wv*yoBJzd><$~DSuSF1;wY5zhEbHUko%i?Tk5S!egHsZ4q
MT<To`^(v<!lqC-mhQJU){#95UEhXtE=4K3P%*@vC9);7#{o!RF1ho9jd^Ry#m^Ihu>~-=GmoH>8S?D@1L_@Yg;6=gfwgyWymkiM
4BEsQUkR>`)<F^D-F~*bL91KZ>Y0egXjtO@-O$O1`wGd@k=YlbNr#&-u(+|ULq{A))z->e^7GGyv_a+F&!1Vqe<7!HB*#3b^_NaU
oHRRxjNq^RP}ZzrGya)q$4Viuf10Z-3GjF%Hu%o9*~1G3u38sz{+R4_t5m+<<IG2@NiK5em)o#m^d3JhOKRwFMetC5Sh;@l8swl<
cGb0EJwGT9+qIv2DNz>R-!)`5e?lAn*x4NoI2`GAjYeqBQK#-uat_(sW%W+x4+56Wjxci8?Dloo0*1v?$ag;#1S{T8)Ox~<g@v=>
ivNDoYjV|QIN<;Q-v2M~%q(f`00Ec-!VLfb{f}IsvBYQl0ssI200dcD
""").decode("ascii")
)

NAMED_EXTRA = ast.literal_eval(
    unpack(b"""
{Wp48S^xk9=GL@E0stWa761SMbT8$j;WzUay<Gr3iOL6K$I37wQbT?WCPB(5f&IO|^Mtb+i4_;%$bz#KPIr2cNaw;(x9Dlt6^i1m
wpt-ljGTLigEe4`6Yzou{y)nB=cWc3`Uw*g!N=?uqG^<cl7Mk>jSAN}U}g7czf<ew{TnEK5zI~W55u8<zz_5i0BAW?|7yT{Ty;6(
X3I*eUcd^7R{RT3OP7CjOIA~i5>zZUmKycvzkSes9{i{>DVE1dN7u{c!{$Cc4++!P-_pqVVS~M^!|Ea?_t7;?Yf-Q!NgOHxwBc~?
+Vf}ldNm0V$djd+&JfuH2fS^bM%K>Pp7gQ;5)Bn=<!8U&f*@Tj%2nJ024C;;(44+&n?tv%^Q-r+o2rPoRLc;QqzXxpJ~DnSd4jR-
T2H>nHC=<f5bEIFG+8f7Dho{<y5d3gg`y)0^H;sUEqgZ9K6~HT25}UqSlAH+Z{?<lPRt3$m%xJ>-?%|R{C)oTH;PYP_X4#yP}wHF
h#V3hnAEL_wW(sZ>>zIPi+M;7(^o|~^zl6DMdw}gS|pSq&G~f70u-y{L${K-dPbOQj2lYWLjt89Ax04fli6f+bmv+EKtv<1-0Sxh
G!WeEauVrY$qN`lqyxO+*~nb+^CWk-`)1u6%rr8<7_D3fkbzVK{tZ(7j-=021r!TX*mYGTQyhwTWJSyAhh8;LyE_o<zeqWjc48R(
(u{5x4SmrwW!*U;r==C{jg{SChWkT_0k#gN)pf!cXb~a9J3VNb+_q3kuByJEUR~FCDl-z8T-Tg8EL7oB^8zKWwuw_9K<4US)UnyS
DK~Q^=ky~CPbaaw8xz%JV)Itws&-)vn@gFmBpQlB55cL|;PXs@c&(xZVp7NkRP>8@V5iy5{AbywFX-(Ox*R&M*y4nxBnD5ceU4B+
M)2OjmSS9n@l~s80V_Q_7T6?6CY^D4tYSQvjF25oKUzGo+-~-cXRBa5?uPkK@XFe#*F|Jo^Y32~zPEOl^sCB>WRkJOKx^4&!Yv!E
u0f4NFQrxZ{l`t}RCV`C7ge0;i>=R|bowy0-I4fUP%>!IhM)!;9CClohk+VBh%d^p(lUlvDyOwri05WO!H@p3n9S0{(%}sfv_PaI
+YqMy9#43S;QmQI4}*O(3&7A~k*t6;2})jH?n)q_c8V*=p%l_8t<v`EJ^31Sy4lawoxc?MKa7Rgr1-MkB@eR4b`s%3#&;;?g|ia2
<%uj#72qm>@6R`*Vh#mO6>=*j!7N^4hBc(k#o5UnNa5H*g}2i17+&tDZUAmwI_g?TMw@wpq2IuZ;4hQ~)jeTx2`k-P4K?TzVF~)<
g6*-m)L?#!>koZG4dRi1n~ivce9CRLcW&S1FE}V>*G^#`rguFK7;@|A(ZE&dZE3J=c_jHy(`pqCt+k5gd6sL!;t*hEjT5E_Crb_)
8~C`jr0RMwrt0h;#KAgyLKcZqxIq|ZH!ot#Gslm{BAfEFLaUCR+NFX3ec|qZ^#6bpWhRsJukquzau~xbJsX~zcR?t!mAJuk&aHA0
6*WlBuQgFqJXx>H{}EF#Oejv3r$9E)FDf+~cFOkD*QDOlzx7KYehupxtVyl|PP@wtDR{IIaIrB0>n3B8*g3E^E!fP~)Vx44Tv55o
f=3h<@*{6XJFDTKg#fDM>JdJ9XMw(Zy~ELy#_jEmhvny)f@s2r(;$98#9$NA2(U7{Um@m{wkTlZe$9yqt_TlBZRXM*Thk=jkvg;(
X;M0^E3lc>dX^mv7HyFO+Yoej<cS_ces0WvsAEhjOc(WBYc^V%S`E@f=drq3D^PO}s7>~-!-Nqz3-;k9hd48ePV@^F_2~4WS`1sZ
jd*L+oZVz;2ZfyfjHbWvQnOeis#Dos1c-6<(ddsb+|19#s?ik~oA@;*G%5|a@RcgFp*}+d=R`j~_howt7n*-%nL#MNjD^#4$=bjC
{c)Eb9tUE(5ja0nc2UTI&rNXHj{VcruIQmF?<kOpq(5tty00RCV)C$#*O_$qZ{MX=Y$3#=9Q?BA;<B}xP>fb1npf_-*RNy);cP$C
1os>iy2GbfLkwZCUG<zXmg+$XNB*F2e-3*t#KHm;>;H)Y_!X0s4ksovhD|+<;?oSQQVFBnbH(Hqnt3d$9N4MjaKHm^JCej!Wp0EG
a%R)j3}v8;x?chnzLJWy^l8_`=6@n30_$%_WQQo$gJXtQrP$!@CA1nL)Rin@)ctUwBRXf+PI*Xv%<y6BoNHi(3BSF%6;pQ^tD>r6
N}2|Zo{PUFqtKhgJCy3krt+t0FEJO29eQM<U8uApPb0RYRK_YhwU0t4T<-W>e0cl8TgOAbP&!~jY%rQyd2ft~Ten0bZ9Fq78cvJ6
C*G>Y!vSg=gyteWzJ`*IH8WO1-2gSPV7}I){Sq0_Eq}61t@FGAd@~41WP$E{MKw-yNnZ7;*f+2uSA?T(U!YI*y)d+cDK!>d4Apnh
*f8szx7Yzya+SALFregltFQqqB2<k8-tr7U*$+e(adSEcr0{x5<|u=Ykl`8q9&gqZd$W$Wc`SdGV~!a`hP}kOSM);iGkK~Co}w*d
empVehCzhkz9nDZM{TkY#GiXCk|yE-qBFscq6#M>hY6O9Er3OC2^>$(+<cgsP31i%YNYu&Xgg;O`RU#PGwXO==p#1m$NC>&Io=qp
(J+wa0LwPuo!z%rvgSYwD<N3v$efF@V$l94D}0vD4M0c{>4OZ>@iine3$S&yhd(7`r}0p<Ec~Nm3iHWSlABl2FnW2~&JRq7n-ahi
K<Qf{Gnx~=Y}v$$s(QFXMJa`e&c?6pL4C=B@T~2#N}2j<darj-gb}=q#3IS<)qpm)2eOc!Cd5VpeLwm;{2-G8XWE&sy%03=3Z!h_
Oew50S*DV3wRT%2%Bn<R2I`f_P*!2|N(`98$`MCZJgK_k?6qoA+zzT(*A{SctCI#FAnV>TFSE{Quul-h02S*g2UR_$*#!w)oDLga
-xW#zrNI-(p>S<x-xo}>mlBIe?SJUOX@B@`*k34!c8HL~gi~2NdyVyTVKPoL)^`E_qIiY&IiaFptgz=BaDK@Bbm6tfok}=Yq2nH-
+v|?lv*s)>yF)X)l0dAMw=h~0O$(whr&u9dwl>8>aLyT7+(%R|vmer<1^!97TsGXC1xMesKHlRm)Osa(9Zy{AQIk{*Sa^y-+57K_
|32hypMfwxGEX#5VCmtl>XyuG{o-zZ2qQQ}B&yjfQbZuj=c}P3T08t(X;drh%ycyeN+7rDlKt2G9UlKvoK_PQJyKT@qRC1FOP9)>
rQMja60P`sXBFtgS5}ys2UixZ`WT-b(t&P2+mz>(h&eox${@CMt|4DYYua2WzXbpn>G%5rL$x-^fD<<!jdnimXh4*aDmMKFgh=x<
uX@uS8&e<uP>o$;<CDcC+elV-mK7(#Of@0n@n|Q7erfrqEPi^@`c{Uwl<!mc$zY(HY`<??i7AxW5fEqPx9$>qquDPA(+*aEcJ2>G
t4$hEjvx;C^kzq72Zrd8qiZZg!A<bN|A>PL_p-AQ{9}Ec?dxl2Aj{yQ6m}g`Ea1hu(8}o6xnu}+826QslDZYLf6I=;I$QxNy|9>Q
<81a}hHA|p1id>3F<z@xU@)?^q(0k^H|>X=^-XhSr(TP%Fk;r^FQNy9wDcaK$;(y-<o%ADK!$WSWc;=!za)YsPOwx1rp<hsCYCnU
xGlQJmNstE*mz(MctC6cw-RfH;_p1QN^7BsXxVYF0f>`*p_7<wL#e2m6xrjwe{u_v%-fHRPi8khR^UuWNG80B1<nJ6kMccN^-P@O
gso!%DUaPg9erS!^I=D&*Seis&k7WR9rTOvd$SI4fz_6$)fNAVaFK5h%};HK5T{{z4ndZNy-6L%X;Q&680gH>!-YN;2+byhQ(usF
?%>wcVD$y}h@<6aIw&1UA4@pw5UnC_Hyij}Xzh-D9ytQmYr^OO%j<wGTH7ZSMt2mT5DkZ}G>gnPM(MA034Sb1F!tV2liwwI?uedd
0p9d+BM20yyY{WeA`o5?)L^IcV~q^F`j{E9hWA3B;A>l74!TMbXkov!$n&!DCrh)6DAM;4<7^!m(r45zBuhl&&T+G5&?zaVyY8$)
pt}Q>5)u{=V_xh=0bvuHXfUn$HgI?C^spAPAgGXuxgbnQ*)EIxb}dI4$b;!_mZU@5p=&f?q<QGV_KI&~<2p?n<|!izOgj~YNSB&9
-AZEBe#mhYCzA3h+#)XB;u;)HQoaW=9?j3Pr#ME;A=8d5R=`t_izPy1(H%Pt#0OuN>Ph6n4X>w~AK=`S?|vJ5H?ra>kfTEa#zufY
?QVMu79f2=8exOR@`IVI^e=pE%WbH&9`$N}THSk5_M;&7_%Znj>}bP<mAxl#K<Z%Q%^#&2y0k+4+^D!W1X#aiD51zKTWI95fspp^
tmFi_;^IT|0k-?exwf5gqFRNN_y$}LH2U8~kva9pKxt+YDscbH>`n-mwE%!cuA0au_Fwu_S0INVzAbw98G>BkOocw@^NM8OP1xz8
|FGX~_S2%TTzgQM&2_&z6&!$VRI%L&&uj`vWmS4ASVg+pln~kPF<?EkzZkmXQ2I#HZQH+WP5UvAbcDp(?9_`<|2S7qof4m&%)H7Y
ksvDkei6y&l<vNcEaG+z=r>U_KkPq5aBvhL$;M^*Vg`+#7i{^vhq2UMb|_u8g!2aWc@l{loiQao${ngXiqfa-<0?|##~9QCC>8K8
g9Vq4)7d;*Wn0KpknR6^SC+23TTfdE8l=vjj2GMxixh-4>6!w4ng=_UPa=w44fnomfVuR?+cn*f9zL%0vb!?wtF>S49GkJ?3$Peo
NiwH~33&omHpe6Dk7q*iB7T1RPBRynyfz^gY1swL!Y+qsW!W2?dn=mHkQAc+_jMwl-2uRKX08*asG|t22@!u5MU=ttrNhL6r#;nz
O@1%PXhK7ik%-8`6kXIT9%`q}cEmLU?uep4hA0eFSd5EiC7(SF?36z(kngaOOuNYZrimySuD{>j<tC@xlXgDv&ArA(bo@!DM+JLO
#n+pZ=1<cLoEtD9RJI)I178aD*HDQqKKqK{c~1yleeQUG;@~-lJ=J$2s0!6D&tpvtlS4QvDqL~9HB$#=%l_=vdS{=)C3FkgvSbTv
%rQ-NufYeQB5{ZU%CL=IAG)i1Z2GG5-l`bo-)6c;CuHQV_=t}r+I-P_qA;TM9uBPq;|aC9MUYV~F1D{IjNp4rr5aGZ!)nrw5ESwL
;~p^#pWB#hF=ig*x8q?3=AeUEflQ`!G!jQA5yh-7NU~8WvTq(LtLTiT7+3Ixf+!ZVSkkFtVFXIeAS!CGXaoHy=X~j_?H*)tkt9N4
m%n4#w0pENAj9v^8&t4S(^W5T&O(L8K_OJmDocmG((cV-HWZVar)la@`9fuOnw*Hm-^hFDV^lEen4$WapWal6a}`^GdRMm3p<&1*
{qeB(*d9Q{E73yLaI-ZVcFYui!@P|{8-yn(rArWXVGpb@=-`Y^-xHo9(co`72U(PE{1{k=WN?VO2`InoFY*!Ey|j^nWdSu}$Hch|
{{rW4)}@P+18d#;TWD?BTFh6ZG|Yz}3XF_Ei<-r8x#k`{=WFLt*!>|ARGjGR?cFN&;{ondK6>*fIM?Tcn8dn852-fC*g7&HHFnjr
{FNEdS|1xe&M`img5{o86|?>-etJ&53c!47x9vHiCsPqPS9SQu7r|A;7&1~T$E-0!2Cz!)a|$k0`tUyT0MRI7AU+-^RgCtd%uBgf
peubL86oL-+EktD&x?#gr6K<g3Npa&>JlhAqvn^Mn!MfTfcnqF)};>=u&f6*b>PO7DqvfwG+#fLx?6W4aNh$DwcL+G>U(Ny4`W8I
Zxps!JDD`!BvAGO{fuOSl7*3*ps;I)^aGHG`N{lxb<}aS>z$q~ffdq((g%Rm)xfv|{Zzj4FF9VojMgh;cfgxE&rR9A^s9;6+gH)P
aBnM;cqKv_2(WPL<Ze1yUDl%Kab9MPdpzA67lb-TcK#8RNow?yTP9Ia_Cr%jmqIghSoabcM=88sEJi1j{ak4`eE3M*H$T#9e1sgA
6Op8W(pSVJM05zjHE~NM={dvba6_XOGx$oIg~fU+q6w>_h&0xCt`UAP&RXanmxmhU{f)v`)`(f{%|6SoRTbc*J7pfLaGLBx3WvLp
3U0M$G6|#<n^C&qI-WQ0GfP-s<pejSv@S@l7=g)48)B8jVo#p)__+PPkm-YYX6v;IKo1Tod+DYcU_OivlWhz5MJhE9!=Oh9|Gpyj
d-zC=gIK6@oPowPk}28d1O4JC8UAIUX0NnG^Vm?ITS5@iq`qPf?42w*qt<ggOJ(98V;el92|1~dTm-7yi{}-w`fV8M9@cEu6Q6JP
pPdR_BZeB25==yha8N$AJ?MibzKcIjc`P5G(X9(V^BeC`P{~qRu1+zIm#8`C(`Cje)LxW#RUB)F;HZRHMImv%wk1zU+CMswO=Y~b
t&o%5#o+cfCQ9N@<Wf(Z3(^l3eM~yeASKwYNvmRLDj;T^vmSRiO2KNB=iN;nkV8RMHKb;uLW7PmhFtCGHy*ng#(b#l=X609YtHAl
X$5>a@=c%XwYc1YY9`2#%97EFIPD1Y0&~nlE;${$wtetlZ-CU|653z;AD4xOabLf-nEQa2a-5MSNkH#o*SWOG^Izlaoj$|dEyX!o
+^@Yw^SPeq{*u39F({~Fci1=R;-M9!+TGenOf<`)LmLiXRM&VRW6vN(k612iSWURv!DEn{x5+i$$uN9w{L7_jnfv7>xv9L#1Dl*E
ok?LFU9jL;0LOXa?CbYo@3y*gPE!|K8cnWKxB-BHbHi>7)0-YY^a{0ot(A?AavyYpX`d`qyyF~T9(A^X1uhU<dKl-7BPk|cEP6gP
R4gl%`8r*ifY2$2;*m#yd?&klWv5|;oWAzfjq*)*PJAe7Z4u;KN5~p()hQA}hbDfm57pY|2ylZBf<UthKby(or>#dIa1QiiKgf3@
Qfz>P2NAz8IKOD9_B)QBjoUKSl2^Rf2n&uHJ-%5U+RpmFUZ>N-D3k*t>NFpIkGkIl#GAXr@Ou%ZXJLSw`KbS1qn-UE(HGv6-V9)5
lP<~jS<&5CWzH<<G}K#W8JMy%e;*1ZlXIGyI-}PF6K85HwmVaIRYVf_5dxl;J0OuDnk?HIh8k)6!uNJqxz7G6UvTm>>Y1@&CIYfL
J?v%>q$cmM<V+IDV)Gcc%2xAJjf#k>f6mNo5O`7`Fausi`8l4?+~zT&q*Y7eHwI(qm>xxKX6w1Z#}eqEa=>s9L7?SbaQ(vlP8h<0
l{H52o9Q00ns2op&Ro~iQBT$u3sdPvcDF*BFb;>kNkP!bjV(=xVYgO(xb}q=>oN~CX5c3)nltPX6-Aee+Va#uC3AyAFd1r`US%`-
<b`Z@AzXB@kjf?AYg~5giIFh46Dxie5VG{paz`c65Zg4gvE@Ga8<C<Fh!D>nG=GL3ZoNkQ8bTn_o-F+tJA!At5s*ERV0lWAv9z9x
ELL9L)1FPU>LaY!xl>r*=<mGnCH~tgeX8`E?!s)gDm!b)F%4?Vo<wxjX&<x*kPqlp0gzui<USw}7YostiGJ}3$1t(ZHa`q<xX03s
HrWsTCT7}o4k{;o#~8VIxrwqN{yeU6XpZYSI7RgM-*!@^lj$_XoQ}!tdsqv0hLyTF>$p%pkBR?=BhDcUg_dGEO?(2lqrj~J$hm=^
4~r*0HkS`K1S52Nxhf1@!b&%3*jGj>@9;>A8@?Jb$S+4>Y4$z(Tf*DA1*UzBj3*|TknmLS2$=%Ouk~-wNRrTuLqvypyEK?AUFY>f
KEHY2u%B>D<V13+;6x5RcuCH8J>b%CMlN=n00000z!)K7&ajng00G%A^zQ@!hVmnNvBYQl0ssI200dcD
""").decode("ascii")
)


def stretched_node(paths):
    """Two repeated copies of every shared basis row; private constants cancel."""
    b, h = binary_node(paths)
    base = tuple(1 + 2 * (x - 1) for x in b)
    if h is None:
        return base, None
    k = len(paths)
    out = [0] * (2 * (len(h) - 1) + k + 1)
    for i, x in enumerate(h):
        for j in range(k + 1):
            out[2 * i + j] += comb(k, j) * x
    return base, tuple(out)


def expanded_heawood():
    core = heawood_graph()
    maps = symmetries(core)
    covered = set()
    counts = Counter()

    def frame(rem):
        _check_index_subset(rem, 21, "simple-graph omitted-edge indices", exact_len=8)
        mask = sum(1 << i for i in rem)
        check(mask not in covered, "repeated simple-graph representative")
        t = tuple(edge for i, edge in enumerate(core) if not mask >> i & 1)
        check(len(t) == 13, "simple-graph projected spanning-tree edge count")
        covered.update(sum(g[i] for i in rem) for g in maps)
        counts["orbits"] += 1
        return tree_paths(14, tuple(core[i] for i in rem), t)

    easy, tail = SIMPLE_CERT
    for rem, labels, keep in easy:
        paths = frame(rem)
        _check_index_subset(labels, len(paths), "contracted witness labels")
        check(type(keep) is int and 0 <= keep < (1 << 13), "contracted witness row mask")
        selected = tuple(paths[i] for i in labels)
        check(keep & ~incidences(selected)[1] == 0, "private row retained in witness")
        ps = tuple(p & keep for p in selected)
        k = len(ps)
        check(rank2(ps) == k, "contracted witness is live")
        d = pop(keep) - k
        forbidden = []
        for l in range(1, k):
            for pos in combinations(range(k), l):
                pp = tuple(ps[i] for i in pos)
                b, sh = incidences(pp)
                if rank2(p & sh for p in pp) < l:
                    forbidden.append((pos, tuple(x - 1 for x in b)))
        check(
            all(
                any(all(m[i] >= x for i, x in zip(pos, gap)) for pos, gap in forbidden)
                for m in powers(k, d)
            ),
            "unblocked contracted top monomial",
        )
        counts["contracted"] += 1
    for rem, unit, labels, k, proof in tail:
        p = frame(rem)
        if unit is not None:
            check(type(unit) is int and 0 <= unit < 13, "simple-graph unit index")
            p = p + (1 << unit,)
        _check_index_subset(labels, len(p), "simple-graph RUP labels")
        cn, _ = problem(tuple(p[i] for i in labels), k, node_fn=stretched_node)
        certify_rup(cn, proof)
        counts["boolean"] += 1
    check(
        len(covered) == spanning_tree_count(14, core) == 50421
        and (counts["orbits"], counts["contracted"], counts["boolean"])
        == (166, 163, 3),
        "simple counterexample incomplete",
    )
    subdivided = []
    for i, (u, v) in enumerate(core):
        for j in (0, 1):
            w = 14 + 2 * i + j
            subdivided.extend(((u, w), (v, w)))
    check(
        len(set(graph_edges(subdivided))) == 84 and bi(adjacency(56, subdivided)),
        "simple counterexample connectivity",
    )
    print(
        "Simple graph",
        56,
        "vertices",
        84,
        "edges; projected tree orbits",
        166,
        "contracted obstructions",
        163,
        "Boolean certificates",
        3,
        "good trees",
        0,
        flush=True,
    )


SIMPLE_CERT = ast.literal_eval(
    unpack(b"""
{Wp48S^xk9=GL@E0stWa761SMbT8$j;3ba*YFz*n7Qq-W76QR^mw)?dY{{Mp-rIQ7bVtao{YZcr8YDtR3Yz}~yVJqCrQcLA<_ZUJ
>)3q;{bcVIfqO-C$wO0<vRnD*!09&%;V}iP{6PzbW`G8ph`PJqDMk(>#YgAbT)Dhi@0B&jzQAs!==f-Y`iqkgr(fz^`rx+#KjxHM
6-$3uhQFa-N_@5zbbV)Yg7-N?!80fg5TVz8aLH})f?bVS<<voRfpO?m&X#?S$lKL1hrMMR@P&bImNh@-Wf`_yV&83^k^|<}Oq<Un
6C2;!ajFqDsW;!lbK8RV87G_P(wCby6-2-2BqY{i#~ZH5pBea?Ajm5uYqS*3KR-O|zZ=nMrRwYtQVgmcH)i3&xrtBWv6~lhUGs3s
Gea3mP)Y9{B3q<n9ui|G8h_3RT-}?cE0#Ns`qKIU|9j#VuXf*^2kWh%_Jg{=kYM4E{|xgPlibwe`N;+>A=u!#<jZwF5(&d1i&f)7
tl!o(K$w0)fWwpO-ITjexY-=_PEN*4zxxP#sG|7gcBnd4$|eF4u<9%ftX6USK9Qc^=fEmx{Joy8R)ItaLlZ2#;S#H_Jj$QZY&+ci
`+)F8w&i$4UK!()XX?hIz`iyfuPpFaVALUw!$MFM#LC058oOY#Ai+8oCN$XQ1NO3yncyB&|LwIvG2;L7R`#UH%|&6T(~V4AFfgyT
esNw;#zW+9dU}u-Ubgg&NWh6qNGTMu$DQBYXCCSJi-Um(`wkr>CG^G;OJL9nQEs!0Kl4aRQSaT$GRqPCoRN;VxjDKM&?E7OIzYJH
5>3K1E5o^VX$&RxxOzIwBm3jk_5r!5N2pWkE4DITh*Dsy<CFEA02FV+S3_I>BF%dGUY!Di0UpHH0v^fV6y+{=3*G|>(qzte7Q$P!
SEe;Zwmz6HMqvjH;O3T669V!k^bx6q7koKX36vMyK5G?Y+)}RIW2T!&gl?4RZf;MkFkvjwQBzQgy%}tqZ&OacTP>w(mm4vx^o|Nc
XVusS2VH)jx1+<QoH!m(c>@}vI^CQE#Av0`nf4Em#N5#3<G-JsIq{&_72o~lQ!(?Nqg*Ce3C}EYGjZoMe}FE**#RWR1%sw7q3hF)
Ov7UU$GiQ&^yWmVWAwR;yzljb-$6jGhl-Wga(4wPh45|Z=M*_h^gI%sT!ZJU?=_<oT|?qo0$TzCV6>&~tomAVXay~-h(9=wi(ED;
c=CSt-&uR~JtQ|)#qDepdZfX0c}nk5wyab^qVa$nSk&ZazCLQ?UM+CYr(|p{3=)LI-Etly6nI^u0d>tX_=MJO;|&Fa7dnE9sW%A~
rLGva{yDhKdlpGi-x*+TA~F1JAd0Dd2Qsgvet;zXTG?nj*q3Y~x|cPFp&IK__kf_w@6its^*o6u1hql6xaeNPRZ?4+T_6feE|PrB
D!~n^`Ku}mk)qfXDVwl~UMuZk>O{N38O3>Lf4g1n2zLAky5T_&3v@2){(pj=B&NYfiDddw9KShKWyLi9C4iEtamHU-p#w$TWTSSS
p|ro2C&!P|?{RP^HBXx2$Nx|t%wE_RFQc#ZArC#|)Wk;(j!EA3d-jI}v%p&z?n9_jI7ns5XSg1~pkd)rW8o;X(9!-)=^N0U%+i$J
szG;hi1fu3+eXkat*IoV^a_!Tzn_zf_lTh{Y|PK<M2<?;a8PXWMpr{}K2ZCew%9<mG@F(rZHFgE?w<h?Zht6Gfv*h)5;Ylf)Q3Ff
5{1;I#cRl1P4zo}w&Jb|SXZWfMjr<3p@a(PBqT+_j^Bp;^K`Gr+AJ0pCy5QLPO^(w6)Mai00000Z=h=)eOSWY00D*zkV^mnjFIEL
vBYQl0ssI200dcD
""").decode("ascii")
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--section",
        choices=(
            "rank5",
            "ternary",
            "graphic",
            "heawood",
            "dense",
            "sums",
            "bench",
            "simple",
        ),
    )
    parser.add_argument(
        "--ranklines", help="optional path to the original Mayhew--Royle catalogue"
    )
    args = parser.parse_args()
    check(
        not any(
            isinstance(x, ast.Assert)
            for x in ast.walk(ast.parse(Path(__file__).read_text()))
        ),
        "bare assert",
    )

    def run(tag):
        return args.section is None or args.section == tag

    if run("rank5"):
        blob = unpack(QUAD_BLOB)
        check(
            len(blob) == 4871 * 512
            and hashlib.sha256(blob).hexdigest()
            == "fdc79655724b885b83d3cc7803eb5f107fda91e34707680e2c3247d41a3ca863",
            "embedded projection",
        )
        if args.ranklines:
            proj = catalogue_projection(args.ranklines)
            check(blob == proj, "original catalogue projection")
            src_sha = hashlib.sha256(Path(args.ranklines).read_bytes()).hexdigest()
            proj_sha = hashlib.sha256(proj).hexdigest()
            print(
                "Catalogue projection verified",
                "source_sha256",
                src_sha,
                "projection_sha256",
                proj_sha,
                flush=True,
            )
        audit_rank5_triples()
        quad_census(blob)
    if run("ternary"):
        ternary_audit()
    if run("heawood"):
        heawood_audit()
    if run("graphic"):
        graph_bound()
    if run("bench"):
        dfs_residual()
        benchmark_graphs()
    if run("simple"):
        expanded_heawood()
    if run("dense"):
        dense_rank_six()
    if run("sums"):
        sums_audit()
        series_and_path_checks()
    print("All requested checks passed.")


if __name__ == "__main__":
    main()

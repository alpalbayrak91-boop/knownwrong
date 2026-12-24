import random


def degrees(p):
    out_deg, in_deg = {}, {}
    for u, v, *w in p["edges"]:
        w = w[0] if p["weight"] else 1
        out_deg[u] = out_deg.get(u, 0) + w
        in_deg[v] = in_deg.get(v, 0) + w
    return out_deg, in_deg


def split(p):
    """(source degree, target degree) of each edge between the chosen nodes, and which of these pairs are total degrees."""
    out_deg, in_deg = degrees(p)
    nodes = p["nodes"] or sorted(set(out_deg) | set(in_deg))
    total = {n: out_deg.get(n, 0) + in_deg.get(n, 0) for n in nodes}
    by = {"out": out_deg, "in": in_deg} if "Di" in p["kind"] else {"out": total, "in": total}
    pairs = [(by[p["x"]].get(e[0], 0), by[p["y"]].get(e[1], 0)) for e in p["edges"] if e[0] in total and e[1] in total]
    return pairs, [(a, b) for a, b in pairs if a in total.values() and b in total.values()]


def defined(p, pairs):
    """A correlation needs two different values on each side."""
    if "Di" not in p["kind"]:
        return len({d for pair in pairs for d in pair}) > 1
    return len({a for a, _ in pairs}) > 1 and len({b for _, b in pairs}) > 1


def sample(rng: random.Random):
    # Two kinds of graph are left out. If all edges have the same degree at one end there is no correlation, in any release.
    # If this is so only for the edges that remain, the affected release returns NaN with a RuntimeWarning: not silent.
    while True:
        n, kind = rng.randint(4, 30), rng.choice(["DiGraph", "DiGraph", "DiGraph", "MultiDiGraph", "Graph", "MultiGraph"])
        shape, edges = rng.choice(["any", "any", "sparse", "two layers"]), []
        for _ in range(rng.randint(n // 2, n + 2) if shape == "sparse" else rng.randint(n, 5 * n)):
            u, v = rng.randrange(n), rng.randrange(n)
            if shape == "two layers":                  # all edges lead from the first half to the second
                u, v = u // 2, n // 2 + v // 2
            if u == v and "Di" not in kind:
                continue
            if "Multi" in kind or not any({u, v} == set(e[:2]) if kind == "Graph" else [u, v] == e[:2] for e in edges):
                edges.append([u, v])
        weight = rng.random() < 0.3
        if weight:
            edges = [e + [rng.choice([1, 2, 3, 5, 0.5]) if rng.random() < 0.8 else round(rng.uniform(0, 9), 2)] for e in edges]
        used = sorted({n for e in edges for n in e[:2]})
        p = {"kind": kind, "edges": edges, "x": rng.choice(["out", "in"]), "y": rng.choice(["in", "out"]), "weight": weight,
             "nodes": None if rng.random() < 0.7 else sorted(rng.sample(used, rng.randint(len(used) // 2, len(used))))}
        if edges and all(defined(p, pairs) for pairs in split(p)):
            return p


def applies(p):
    if "Di" not in p["kind"]:
        return False
    pairs, both_are_totals = split(p)
    return len(both_are_totals) < len(pairs)


def workaround(p):
    import networkx as nx

    G = getattr(nx, p["kind"])()
    for u, v, *w in p["edges"]:
        G.add_edge(u, v, **({"w": w[0]} if w else {}))
    return float(nx.degree_pearson_correlation_coefficient(G, x=p["x"], y=p["y"], weight="w" if p["weight"] else None,
                                                           nodes=p["nodes"]))

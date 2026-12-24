"""networkx 2.6 numbers the rows of the degree mixing matrix by total degree only. In a directed graph the matrix holds
in-degrees and out-degrees; edges with a degree that is not the total degree of any node are lost."""
import math


def graph(kind, edges, x="out", y="in", weight=False, nodes=None):
    return {"kind": kind, "edges": edges, "x": x, "y": y, "weight": weight, "nodes": nodes}


def cases():
    links = [[1, 4], [2, 3], [0, 5], [2, 6], [1, 3], [3, 4], [1, 5], [0, 6], [2, 4]]
    return [
        ("directed graph, defaults", True, graph("DiGraph", links)),
        ("in-degree of the source, out-degree of the target", True,
         graph("DiGraph", [[10, 6], [10, 0], [1, 11], [4, 0], [3, 11], [8, 3], [1, 0], [0, 3], [5, 11], [8, 10], [6, 10],
                           [7, 6]], x="in", y="out")),
        ("weighted degrees", True,
         graph("DiGraph", [[5, 1, 5], [8, 0, 1], [6, 9, 3], [7, 3, 2.95], [0, 1, 5], [1, 2, 1], [4, 6, 2], [0, 8, 3],
                           [10, 4, 1.63], [2, 1, 3.44], [1, 0, 1.69]], weight=True)),
        ("parallel edges", True,
         graph("MultiDiGraph", [[1, 7], [7, 6], [5, 7], [0, 7], [6, 2], [0, 5], [7, 0], [5, 4], [1, 0], [1, 2], [7, 2],
                                [2, 4]], x="out", y="out")),
        ("the first graph, undirected", False, graph("Graph", links)),
        ("sources without incoming, targets without outgoing edges: in and out are total degrees", False,
         graph("DiGraph", [[0, 5], [0, 6], [0, 7], [1, 5], [1, 6], [2, 5], [3, 8]])),
        ("every in-degree and out-degree of an edge is also a total degree", False,
         graph("DiGraph", [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [4, 5], [6, 0]])),
    ]


def observed(p):
    import networkx as nx

    G = getattr(nx, p["kind"])()
    for u, v, *w in p["edges"]:
        G.add_edge(u, v, **({"w": w[0]} if w else {}))
    return float(nx.degree_assortativity_coefficient(G, x=p["x"], y=p["y"], weight="w" if p["weight"] else None,
                                                     nodes=p["nodes"]))


def pairs(p):
    """(degree of the source, degree of the target) of every edge between the chosen nodes."""
    out_deg, in_deg = {}, {}
    for u, v, *w in p["edges"]:
        w = w[0] if p["weight"] else 1
        out_deg[u] = out_deg.get(u, 0) + w
        in_deg[v] = in_deg.get(v, 0) + w
    chosen = [e[:2] for e in p["edges"] if p["nodes"] is None or (e[0] in p["nodes"] and e[1] in p["nodes"])]
    if "Di" in p["kind"]:
        by = {"out": out_deg, "in": in_deg}
        return [(by[p["x"]].get(u, 0), by[p["y"]].get(v, 0)) for u, v in chosen]
    deg = {n: out_deg.get(n, 0) + in_deg.get(n, 0) for n in list(out_deg) + list(in_deg)}
    return [(deg[a], deg[b]) for u, v in chosen for a, b in ((u, v), (v, u))]


def expected(p):
    # The documentation defines it as the Pearson correlation of the degrees at the two ends of an edge.
    xy = pairs(p)
    mx, my = (math.fsum(c) / len(xy) for c in zip(*xy))
    return (math.fsum((x - mx) * (y - my) for x, y in xy)
            / math.sqrt(math.fsum((x - mx) ** 2 for x, _ in xy) * math.fsum((y - my) ** 2 for _, y in xy)))


def same(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-9)

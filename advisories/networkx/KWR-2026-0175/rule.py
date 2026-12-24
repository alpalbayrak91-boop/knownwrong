import random
from itertools import permutations


def sample(rng: random.Random):
    kind = rng.choice(["Graph", "Graph", "DiGraph", "MultiGraph", "MultiDiGraph"])

    def some(names, p_edge):
        nodes = [[n, rng.choice(labels)] for n in names]
        pairs = [(a, b) for i, a in enumerate(names) for b in names[:i]]
        if "Di" in kind:                               # one direction only: ISMAGS confuses a->b with a<->b in 3.7 too
            pairs = [rng.choice([(a, b), (b, a)]) for a, b in pairs]
        return nodes, [[a, b, rng.choice(bonds)] for a, b in pairs if rng.random() < p_edge]

    labels = rng.sample(["C", "N", "O", None], rng.randint(1, 3))
    bonds = rng.sample(["single", "double", None], rng.randint(1, 2))
    nodes, edges = some(list(range(rng.randint(1, 6))), rng.choice([0.2, 0.4, 0.7]))
    if rng.random() < 0.75:                            # a piece of the graph
        keep = rng.sample(nodes, rng.randint(1, min(4, len(nodes))) if rng.random() < 0.8 else len(nodes))
        new = {n: "abcdef"[i] for i, (n, _) in enumerate(keep)}
        sub_nodes = [[new[n], label] for n, label in keep]
        sub_edges = [[new[u], new[v], label] for u, v, label in edges if u in new and v in new]
    else:
        sub_nodes, sub_edges = some("abc"[:rng.randint(1, 3)], 0.5)
    return {"kind": kind, "nodes": nodes, "edges": edges, "sub_nodes": sub_nodes, "sub_edges": sub_edges,
            "node_match": rng.choice([None, "label", "label", "all"]), "edge_match": rng.choice([None, "label", "label", "all"]),
            "method": rng.choice(["find_isomorphisms", "find_isomorphisms", "subgraph_isomorphisms_iter",
                                  "subgraph_is_isomorphic", "isomorphisms_iter", "is_isomorphic"]),
            "symmetry": rng.random() < 0.5}


def unmatched(function, things, sub_things):
    """Is there a node (edge) in the graph that matches none in the subgraph?"""
    if function is None:
        return False
    label = (lambda x: x[-1]) if function == "label" else (lambda x: "any")
    return bool({label(x) for x in things} - {label(x) for x in sub_things})


def occurs(p):
    """Does the subgraph occur in the graph?"""
    def table(edges):
        both = edges if "Di" in p["kind"] else edges + [[v, u, label] for u, v, label in edges]
        return {(u, v): p["edge_match"] != "label" or [label] for u, v, label in both}

    edge, sub_edge, names = table(p["edges"]), table(p["sub_edges"]), [s for s, _ in p["sub_nodes"]]
    for places in permutations(p["nodes"], len(names)):
        if p["node_match"] == "label" and any(a[1] != b[1] for a, b in zip(places, p["sub_nodes"])):
            continue
        at = {s: n[0] for s, n in zip(names, places)}
        if all(edge.get((at[s], at[t])) == sub_edge.get((s, t)) for s in names for t in names if s != t):
            return True
    return False


def applies(p):
    if p["method"] in ("isomorphisms_iter", "is_isomorphic"):          # these need the same number of nodes and are right
        return False
    return (unmatched(p["node_match"], p["nodes"], p["sub_nodes"])
            or unmatched(p["edge_match"], p["edges"], p["sub_edges"])) and occurs(p)


def workaround(p):
    import networkx as nx
    from networkx.algorithms import isomorphism as iso

    G, S = getattr(nx, p["kind"])(), getattr(nx, p["kind"])()
    for g, nodes, edges in ((G, p["nodes"], p["edges"]), (S, p["sub_nodes"], p["sub_edges"])):
        for n, label in nodes:
            g.add_node(n, **({} if label is None else {"label": label}))
        for u, v, label in edges:
            g.add_edge(u, v, **({} if label is None else {"label": label}))
    same_edge = iso.categorical_multiedge_match if "Multi" in p["kind"] else iso.categorical_edge_match
    node_match = {"label": iso.categorical_node_match("label", None), "all": lambda a, b: True, None: None}[p["node_match"]]
    edge_match = {"label": same_edge("label", None), "all": lambda a, b: True, None: None}[p["edge_match"]]
    matcher = getattr(iso, p["kind"] + "Matcher")(G, S, node_match, edge_match)
    found = list(matcher.subgraph_isomorphisms_iter())
    if p["method"] == "subgraph_is_isomorphic":
        return bool(found)
    if p["symmetry"]:                                  # one match for each set of graph nodes
        return sorted(sorted(m) for m in {frozenset(m): m for m in found}.values())
    return sorted(sorted([a, b] for a, b in m.items()) for m in found)

"""ISMAGS sorts nodes and edges into classes of equal label. In networkx 3.6 a class that only the graph has is counted
as a class that the graph lacks, and the search ends before it starts."""
from itertools import permutations

# N1-C2-C3(=O4)-O5: the heavy atoms of glycine
NODES = [[1, "N"], [2, "C"], [3, "C"], [4, "O"], [5, "O"]]
EDGES = [[1, 2, "single"], [2, 3, "single"], [3, 4, "double"], [3, 5, "single"]]


def search(sub_nodes, sub_edges, node_match=None, edge_match=None, method="find_isomorphisms", symmetry=True, kind="Graph",
           nodes=NODES, edges=EDGES):
    return {"kind": kind, "nodes": nodes, "edges": edges, "sub_nodes": sub_nodes, "sub_edges": sub_edges,
            "node_match": node_match, "edge_match": edge_match, "method": method, "symmetry": symmetry}


def cases():
    c_o = ([["a", "C"], ["b", "O"]], [["a", "b", "single"]])
    acid = ([["x", "O"], ["y", "C"], ["z", "O"]], [["x", "y", "double"], ["y", "z", "single"]])
    chain = ([["a", "N"], ["b", "C"], ["c", "C"], ["d", "O"]], [["a", "b", "single"], ["b", "c", "single"], ["c", "d", "double"]])
    return [
        ("C-O in glycine, compare elements", True, search(*c_o, node_match="label")),
        ("single bond, compare bonds", True, search(*c_o, edge_match="label")),
        ("carboxyl group, all mappings", True, search(*acid, node_match="label", edge_match="label", symmetry=False)),
        ("is there a carboxyl group?", True, search(*acid, node_match="label", method="subgraph_is_isomorphic")),
        ("one carbon, every edge accepted", True, search([["a", "C"]], [], edge_match="all")),
        ("directed graph", True, search(*c_o, node_match="label", kind="DiGraph")),
        ("no match functions", False, search(*c_o)),
        ("the subgraph has all elements of the graph", False, search(*chain, node_match="label")),
        ("the subgraph has all kinds of bonds", False, search(*acid, edge_match="label")),
        ("an element that the graph lacks", False, search([["a", "C"], ["b", "S"]], [["a", "b", "single"]], node_match="label")),
        ("no such place in the graph", False, search([["a", "N"], ["b", "O"]], [["a", "b", "single"]], node_match="label")),
    ]


def build(kind, nodes, edges):
    import networkx as nx

    G = getattr(nx, kind)()
    for n, label in nodes:
        G.add_node(n, **({} if label is None else {"label": label}))
    for u, v, label in edges:
        G.add_edge(u, v, **({} if label is None else {"label": label}))
    return G


def functions(p):
    from networkx.algorithms import isomorphism as iso

    edges = iso.categorical_multiedge_match if "Multi" in p["kind"] else iso.categorical_edge_match
    known = {"node_match": {"label": iso.categorical_node_match("label", None), "all": lambda a, b: True},
             "edge_match": {"label": edges("label", None), "all": lambda a, b: True}}
    return {name: f[p[name]] for name, f in known.items() if p[name]}


def plain(p, mappings):
    """All mappings; or, one for each place, the places: only the choice between symmetric mappings is left open."""
    if p["symmetry"]:
        return sorted(sorted(m) for m in mappings)
    return sorted(sorted([a, b] for a, b in m.items()) for m in mappings)


def observed(p):
    from networkx.algorithms.isomorphism import ISMAGS

    G, S = build(p["kind"], p["nodes"], p["edges"]), build(p["kind"], p["sub_nodes"], p["sub_edges"])
    found = getattr(ISMAGS(G, S, **functions(p)), p["method"])(symmetry=p["symmetry"])
    return found if isinstance(found, bool) else plain(p, found)


def expected(p):
    # Definition: assign different graph nodes to the nodes of the subgraph, so that nodes match and two of them are joined by
    # an edge in the subgraph exactly if they are in the graph, and these edges match.
    def lookup(edges):
        both = edges if "Di" in p["kind"] else edges + [[v, u, label] for u, v, label in edges]
        return {(u, v): [label] if p["edge_match"] == "label" else "any" for u, v, label in both}

    label, sub_label = dict(p["nodes"]), dict(p["sub_nodes"])
    edge, sub_edge, S = lookup(p["edges"]), lookup(p["sub_edges"]), list(sub_label)
    found = []
    for places in permutations(label, len(S)):
        at = dict(zip(S, places))
        if (p["node_match"] != "label" or all(label[at[s]] == sub_label[s] for s in S)) and all(
                edge.get((at[s], at[t])) == sub_edge.get((s, t)) for s in S for t in S if s != t):
            found.append({at[s]: s for s in S})
    if p["method"] in ("isomorphisms_iter", "is_isomorphic"):                         # the whole graph has to match
        found = found if len(S) == len(label) else []
    if p["method"].endswith("is_isomorphic"):
        return bool(found)
    # The symmetric versions of a mapping are those onto the same graph nodes.
    return plain(p, {frozenset(m): m for m in found}.values() if p["symmetry"] else found)

"""ISMAGS drops valid matches when a callable creates a graph-only color."""
from itertools import permutations


def make_payload(match, sub_nodes, sub_edges, g_colors=None, s_colors=None,
                 edge_label=None):
    edge = [0, 1] if edge_label is None else [0, 1, {"label": edge_label}]
    return {
        "g_nodes": [0, 1],
        "g_edges": [edge],
        "g_colors": g_colors or {},
        "s_nodes": sub_nodes,
        "s_edges": sub_edges,
        "s_colors": s_colors or {},
        "match": match,
    }


def cases():
    return [
        ("edgeless subgraph, accept-all edge_match", True,
         make_payload("all_edges", [0], [])),
        ("edgeless subgraph, graph-only edge label color", True,
         make_payload("edge_labels", [0], [], edge_label="a")),
        ("graph-only blue node color, red node still matches", True,
         make_payload("nodes", [0], [],
                      g_colors={0: "red", 1: "blue"},
                      s_colors={0: "red"})),
        # Near misses: no callable, no graph-only color, or a genuine
        # subgraph-only color.
        ("same edgeless subgraph without a match callable", False,
         make_payload(None, [0], [])),
        ("subgraph also has an edge, so no edge-color padding", False,
         make_payload("all_edges", [0, 1], [[0, 1]])),
        ("graph and subgraph have only the shared red node color", False,
         make_payload("nodes", [0], [],
                      g_colors={0: "red", 1: "red"},
                      s_colors={0: "red"})),
        ("blue occurs only in the subgraph, so no match exists", False,
         make_payload("nodes", [0], [],
                      g_colors={0: "red", 1: "red"},
                      s_colors={0: "blue"})),
    ]


def observed(p):
    import networkx as nx
    from networkx.algorithms.isomorphism import ISMAGS

    graph = nx.Graph()
    graph.add_nodes_from(p["g_nodes"])
    graph.add_edges_from(p["g_edges"])
    for node, color in p["g_colors"].items():
        graph.nodes[node]["color"] = color

    subgraph = nx.Graph()
    subgraph.add_nodes_from(p["s_nodes"])
    subgraph.add_edges_from(p["s_edges"])
    for node, color in p["s_colors"].items():
        subgraph.nodes[node]["color"] = color

    kwargs = {}
    if p["match"] == "all_edges":
        kwargs["edge_match"] = lambda e1, e2: True
    elif p["match"] == "edge_labels":
        kwargs["edge_match"] = (
            lambda e1, e2: e1.get("label") == e2.get("label")
        )
    elif p["match"] == "nodes":
        kwargs["node_match"] = (
            lambda n1, n2: n1.get("color") == n2.get("color")
        )

    mappings = ISMAGS(graph, subgraph, **kwargs).find_isomorphisms(
        symmetry=False
    )
    # Canonical nested lists avoid depending on mapping or yield order.
    return sorted(
        [[list(item) for item in sorted(mapping.items())]
         for mapping in mappings]
    )


def adjacency(nodes, edges):
    result = {node: {} for node in nodes}
    for edge in edges:
        u, v = edge[:2]
        attrs = edge[2] if len(edge) == 3 else {}
        result[u][v] = attrs
        result[v][u] = attrs
    return result


def expected(p):
    # Brute-force the subgraph-isomorphism definition: enumerate injections,
    # require matching node colors when requested, and preserve adjacency and
    # non-adjacency. The API documents result keys as "nodes from graph" and
    # values as nodes from subgraph, so invert each injection at the end.
    g_adj = adjacency(p["g_nodes"], p["g_edges"])
    s_adj = adjacency(p["s_nodes"], p["s_edges"])
    answer = []

    for image in permutations(p["g_nodes"], len(p["s_nodes"])):
        mapping = dict(zip(p["s_nodes"], image))

        if p["match"] == "nodes" and any(
            p["g_colors"].get(mapping[u]) != p["s_colors"].get(u)
            for u in p["s_nodes"]
        ):
            continue

        valid = True
        for i, u in enumerate(p["s_nodes"]):
            for v in p["s_nodes"][i + 1:]:
                gu, gv = mapping[u], mapping[v]
                sub_edge = v in s_adj[u]
                graph_edge = gv in g_adj[gu]
                if sub_edge != graph_edge:
                    valid = False
                    break
                if (sub_edge and p["match"] == "edge_labels" and
                        s_adj[u][v].get("label") !=
                        g_adj[gu][gv].get("label")):
                    valid = False
                    break
            if not valid:
                break

        if valid:
            answer.append(sorted([mapping[u], u] for u in p["s_nodes"]))

    return sorted(answer)

"""networkx 2.6 drops directed edges whose endpoint degrees are absent from the total-degree map."""
import math


def cases():
    return [
        (
            "issue #4998 example",
            True,
            {
                "directed": True,
                "edges": [[0, 3], [1, 0], [1, 2], [2, 4], [4, 1], [4, 3], [4, 2]],
            },
        ),
        (
            "six-edge directed graph with positive correlation",
            True,
            {
                "directed": True,
                "edges": [[1, 0], [1, 2], [2, 4], [4, 1], [4, 3], [4, 2]],
            },
        ),
        (
            "six-edge directed graph with negative correlation",
            True,
            {
                "directed": True,
                "edges": [[0, 3], [1, 0], [1, 2], [2, 4], [4, 1], [4, 3]],
            },
        ),
        (
            "directed, every edge endpoint degree occurs as a total degree",
            False,
            {"directed": True, "edges": [[0, 2], [0, 3], [1, 2]]},
        ),
        (
            "directed, larger complete degree mapping",
            False,
            {
                "directed": True,
                "edges": [[0, 3], [0, 4], [1, 3], [1, 4], [2, 4]],
            },
        ),
        (
            "undirected path is outside the directed-graph condition",
            False,
            {"directed": False, "edges": [[0, 1], [1, 2], [2, 3]]},
        ),
    ]


def observed(p):
    import networkx as nx

    G = nx.DiGraph() if p["directed"] else nx.Graph()
    G.add_edges_from(p["edges"])
    return float(nx.degree_assortativity_coefficient(G))


def expected(p):
    # The documented quantity is "the Pearson correlation of the degrees at
    # either end of an edge". Directed defaults x="out" and y="in" therefore
    # make u -> v contribute (out_degree(u), in_degree(v)); an undirected edge
    # contributes both endpoint orders to the symmetric mixing matrix.
    edges = p["edges"]
    nodes = {n for edge in edges for n in edge}

    if p["directed"]:
        out_degree = {n: 0 for n in nodes}
        in_degree = {n: 0 for n in nodes}
        for u, v in edges:
            out_degree[u] += 1
            in_degree[v] += 1
        pairs = [(out_degree[u], in_degree[v]) for u, v in edges]
    else:
        degree = {n: 0 for n in nodes}
        for u, v in edges:
            degree[u] += 1
            degree[v] += 1
        pairs = []
        for u, v in edges:
            pairs.append((degree[u], degree[v]))
            pairs.append((degree[v], degree[u]))

    # Pearson's r in integer-sum form avoids any numerical library:
    # (n*sum(xy)-sum(x)*sum(y)) / sqrt((n*sum(x^2)-sum(x)^2) *
    #                                  (n*sum(y^2)-sum(y)^2)).
    n = len(pairs)
    sx = sum(x for x, y in pairs)
    sy = sum(y for x, y in pairs)
    sxy = sum(x * y for x, y in pairs)
    sxx = sum(x * x for x, y in pairs)
    syy = sum(y * y for x, y in pairs)
    numerator = n * sxy - sx * sy
    x_variance = n * sxx - sx * sx
    y_variance = n * syy - sy * sy
    return numerator / math.sqrt(x_variance * y_variance)

"""dendrogram mis-colors direct leaves of zero-height linkage merges."""
import math


def cases():
    # The well-separated pairs make the intended coloring unambiguous:
    # within-pair merges are below the default threshold and all other
    # merges are above it.  Near misses only make zero distances positive.
    return [
        ("two duplicate pairs", True,
         {"x": [[0.0, 0.0], [0.0, 0.0],
                [10.0, 0.0], [10.0, 0.0]]}),
        ("one duplicate and one positive-distance pair", True,
         {"x": [[0.0, 0.0], [0.0, 0.0],
                [10.0, 0.0], [10.0, 0.1]]}),
        ("three duplicate pairs", True,
         {"x": [[0.0, 0.0], [0.0, 0.0],
                [10.0, 0.0], [10.0, 0.0],
                [20.0, 0.0], [20.0, 0.0]]}),
        ("two positive-distance pairs", False,
         {"x": [[0.0, 0.0], [0.0, 0.1],
                [10.0, 0.0], [10.0, 0.1]]}),
        ("both pair distances positive", False,
         {"x": [[0.0, 0.0], [0.0, 0.2],
                [10.0, 0.0], [10.0, 0.1]]}),
        ("three positive-distance pairs", False,
         {"x": [[0.0, 0.0], [0.0, 0.1],
                [10.0, 0.0], [10.0, 0.1],
                [20.0, 0.0], [20.0, 0.1]]}),
    ]


def observed(p):
    import numpy as np
    from scipy.cluster.hierarchy import dendrogram, linkage

    z = linkage(np.array(p["x"], dtype=float), "single")
    d = dendrogram(z, no_plot=True)
    # leaves_color_list is in plotted leaf order.  Put it back into original
    # observation order so expected() can describe clusters by input index.
    colors = [None] * len(p["x"])
    for leaf, color in zip(d["leaves"], d["leaves_color_list"]):
        colors[int(leaf)] = str(color)
    return colors


def expected(p):
    # The documentation specifies color_threshold = 0.7*max(Z[:, 2]) by
    # default, with descendants of each first node below that cut sharing a
    # color.  For single linkage, Kruskal's algorithm supplies the merge
    # heights, and clusters at the cut are connected components of edges
    # whose lengths are at most the cut.
    x = p["x"]
    n = len(x)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            distance = math.sqrt(sum((a - b) ** 2
                                     for a, b in zip(x[i], x[j])))
            edges.append((distance, i, j))
    edges.sort()

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    heights = []
    for distance, i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            heights.append(distance)

    threshold = 0.7 * max(heights)
    parent = list(range(n))
    for distance, i, j in edges:
        if distance <= threshold:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

    # In every case these components are pairs, and inter-pair merges are
    # above the threshold.  Thus equal component labels, and only those,
    # must have equal leaf colors.  Palette names themselves are arbitrary.
    return [str(find(i)) for i in range(n)]


def same(a, b):
    def partition(values):
        groups = {}
        for i, value in enumerate(values):
            groups.setdefault(value, []).append(i)
        return sorted(tuple(group) for group in groups.values())

    return partition(a) == partition(b)

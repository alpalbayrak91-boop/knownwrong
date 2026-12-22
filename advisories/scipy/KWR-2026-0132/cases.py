"""dendrogram mis-colors direct leaves of zero-height linkage merges."""
import math


def cases():
    # The well-separated pairs make the intended coloring unambiguous:
    # within-pair merges are below the default threshold and all other
    # merges are above it. Near misses only make zero distances positive.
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
    from scipy.cluster.hierarchy import dendrogram, linkage

    z = linkage(p["x"], "single")
    d = dendrogram(z, no_plot=True)
    leaf_colors = d.get("leaves_color_list")

    if leaf_colors is None:
        # Older releases did not return leaves_color_list. Recover it from
        # their public link data. Leaves are at x = 5, 15, ...; endpoints at
        # cluster centers must not be mistaken for leaves.
        leaf_colors = [None] * len(d["leaves"])
        leaf_at_x = {5.0 + 10.0 * i: i
                     for i in range(len(leaf_colors))}
        for xs, ys, color in zip(d["icoord"], d["dcoord"],
                                 d["color_list"]):
            for x, y in zip(xs, ys):
                i = leaf_at_x.get(float(x))
                if i is not None and float(y) == 0.0:
                    leaf_colors[i] = color

    # Leaf colors are in plotted order. Put them into original observation
    # order so expected() can describe clusters by input index.
    colors = [None] * len(p["x"])
    for leaf, color in zip(d["leaves"], leaf_colors):
        colors[int(leaf)] = str(color)
    return colors


def expected(p):
    # The documentation gives t = 0.7*max(Z[:, 2]) by default and says:
    # "Colors all the descendent links below a cluster node k the same color
    # if k is the first node below the cut threshold t." For single linkage,
    # Kruskal's algorithm supplies the merge heights. On these well-separated
    # inputs, the color groups are connected components of edges shorter
    # than t.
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
        if distance < threshold:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

    # Palette names are arbitrary: equal component labels, and only those,
    # must have equal leaf colors.
    return [str(find(i)) for i in range(n)]


def same(a, b):
    def partition(values):
        groups = {}
        for i, value in enumerate(values):
            groups.setdefault(value, []).append(i)
        return sorted(tuple(group) for group in groups.values())

    return partition(a) == partition(b)

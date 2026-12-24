"""dendrogram overwrites one leaf of a zero-height cluster when its parent merge is at or above color_threshold."""
import math


def cases():
    return [
        ("single linkage, two duplicate pairs", True,
         {"x": [[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [10.0, 0.0]],
          "method": "single", "color_threshold": None, "above_threshold_color": "C0", "orientation": "top"}),
        ("ward linkage, custom threshold and orientation", True,
         {"x": [[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [10.0, 0.0]],
          "method": "ward", "color_threshold": 5.0, "above_threshold_color": "k", "orientation": "left"}),
        ("direct Z, zero-height pair joined at color_threshold", True,
         {"z": [[0, 1, 0.0, 2], [2, 3, 4.0, 2], [4, 5, 6.0, 4]],
          "color_threshold": 6.0, "above_threshold_color": "C0", "orientation": "bottom"}),
        ("zero-height pair first joined below color_threshold", False,
         {"z": [[0, 1, 0.0, 2], [4, 2, 1.0, 3], [5, 3, 10.0, 4]],
          "color_threshold": None, "above_threshold_color": "C0", "orientation": "top"}),
        ("positive within-pair distances", False,
         {"x": [[0.0, 0.0], [0.0, 0.1], [10.0, 0.0], [10.0, 0.1]],
          "method": "complete", "color_threshold": None, "above_threshold_color": "C0", "orientation": "top"}),
        ("color_threshold=0 colors all leaves uniformly", False,
         {"x": [[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [10.0, 0.0]],
          "method": "average", "color_threshold": 0.0, "above_threshold_color": "C0", "orientation": "top"}),
    ]


def observed(p):
    from scipy.cluster.hierarchy import dendrogram, linkage

    if "z" in p:
        z = p["z"]
        n = len(z) + 1
    else:
        z = linkage(p["x"], p.get("method", "single"))
        n = len(p["x"])
    d = dendrogram(
        z,
        no_plot=True,
        color_threshold=p.get("color_threshold"),
        above_threshold_color=p.get("above_threshold_color", "C0"),
        orientation=p.get("orientation", "top"),
    )
    leaf_colors = d.get("leaves_color_list")
    if leaf_colors is None:
        leaf_colors = [None] * len(d["leaves"])
        leaf_at_x = {5.0 + 10.0 * i: i for i in range(len(leaf_colors))}
        for xs, ys, color in zip(d["icoord"], d["dcoord"], d["color_list"]):
            for x, y in zip(xs, ys):
                i = leaf_at_x.get(float(x))
                if i is not None and float(y) == 0.0:
                    leaf_colors[i] = color

    colors = [None] * n
    for leaf, color in zip(d["leaves"], leaf_colors):
        colors[int(leaf)] = str(color)
    return colors


def _linkage_stdlib(x, method):
    n = len(x)
    clusters = {i: [i] for i in range(n)}
    next_id = n

    def dist(a, b):
        return math.sqrt(sum((u - v) ** 2 for u, v in zip(x[a], x[b])))

    def cdist(c1, c2):
        pts1, pts2 = clusters[c1], clusters[c2]
        if method == "single":
            return min(dist(a, b) for a in pts1 for b in pts2)
        if method == "complete":
            return max(dist(a, b) for a in pts1 for b in pts2)
        if method == "average":
            return sum(dist(a, b) for a in pts1 for b in pts2) / (len(pts1) * len(pts2))
        d = len(x[0])
        m1 = [sum(x[a][k] for a in pts1) / len(pts1) for k in range(d)]
        m2 = [sum(x[b][k] for b in pts2) / len(pts2) for k in range(d)]
        sq = sum((u - v) ** 2 for u, v in zip(m1, m2))
        return math.sqrt(2.0 * len(pts1) * len(pts2) / (len(pts1) + len(pts2)) * sq)

    z = []
    active = list(range(n))
    while len(active) > 1:
        best = None
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                a, b = active[i], active[j]
                cand = (cdist(a, b), a, b)
                if best is None or cand < best:
                    best = cand
        d, a, b = best
        if a > b:
            a, b = b, a
        members = clusters.pop(a) + clusters.pop(b)
        clusters[next_id] = members
        active.remove(a)
        active.remove(b)
        active.append(next_id)
        z.append([a, b, d, len(members)])
        next_id += 1
    return z


def expected(p):
    z = p["z"] if "z" in p else _linkage_stdlib(p["x"], p.get("method", "single"))
    n = len(z) + 1
    ct = p.get("color_threshold")
    if ct is None:
        ct = 0.7 * max(row[2] for row in z)
    above = p.get("above_threshold_color", "C0")
    if ct <= 0:
        return [above] * n
    palette = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]
    colors = [above] * n
    color_idx = [0]

    def assign(node, inherited, below):
        if node < n:
            colors[node] = inherited
            return
        a, b, h, _ = z[node - n]
        a, b = int(a), int(b)
        if h >= ct:
            assign(a, above, False)
            assign(b, above, False)
        else:
            if not below:
                c = palette[color_idx[0] % len(palette)]
                color_idx[0] += 1
            else:
                c = inherited
            assign(a, c, True)
            assign(b, c, True)

    assign(2 * n - 2, above, False)
    return colors


def same(a, b):
    def partition(values):
        groups = {}
        for i, value in enumerate(values):
            groups.setdefault(value, []).append(i)
        return sorted(tuple(group) for group in groups.values())

    return partition(a) == partition(b)

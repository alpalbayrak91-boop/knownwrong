import math
import random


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


def sample(rng: random.Random):
    method = rng.choice(["single", "complete", "average", "ward"])
    above = rng.choice(["C0", "k", "grey", "C1", "b"])
    orientation = rng.choice(["top", "bottom", "left", "right"])
    ct = rng.choice([None, 0.0, -1.0, 0.5, 3.0, 8.0, 20.0])
    kind = rng.choice(["dup_pair_far", "two_dup_pairs", "dup_joined_low", "triple_dup", "all_same", "all_pos", "direct_z"])
    if kind == "dup_pair_far":
        dim = rng.choice([1, 2, 3])
        p0 = [0.0] * dim
        p1 = [round(rng.uniform(8.0, 14.0), 3)] + [0.0] * (dim - 1)
        x = [list(p0), list(p0), p1]
        return {"x": x, "method": method, "color_threshold": ct,
                "above_threshold_color": above, "orientation": orientation}
    if kind == "two_dup_pairs":
        d = round(rng.uniform(8.0, 14.0), 3)
        x = [[0.0, 0.0], [0.0, 0.0], [d, 0.0], [d, 0.0]]
        return {"x": x, "method": method, "color_threshold": ct,
                "above_threshold_color": above, "orientation": orientation}
    if kind == "dup_joined_low":
        near = round(rng.uniform(0.2, 1.5), 3)
        far = round(rng.uniform(10.0, 15.0), 3)
        x = [[0.0, 0.0], [0.0, 0.0], [near, 0.0], [far, 0.0]]
        return {"x": x, "method": method, "color_threshold": ct,
                "above_threshold_color": above, "orientation": orientation}
    if kind == "triple_dup":
        far = round(rng.uniform(9.0, 15.0), 3)
        x = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [far, 0.0]]
        return {"x": x, "method": method, "color_threshold": ct,
                "above_threshold_color": above, "orientation": orientation}
    if kind == "all_same":
        n = rng.randint(2, 5)
        x = [[1.0, 2.0] for _ in range(n)]
        return {"x": x, "method": method, "color_threshold": ct,
                "above_threshold_color": above, "orientation": orientation}
    if kind == "all_pos":
        d1 = round(rng.uniform(0.1, 1.0), 3)
        d2 = round(rng.uniform(0.1, 1.0), 3)
        x = [[0.0, 0.0], [0.0, d1], [10.0, 0.0], [10.0, d2]]
        return {"x": x, "method": method, "color_threshold": ct,
                "above_threshold_color": above, "orientation": orientation}
    h0 = rng.choice([0.0, 0.0, 0.4])
    h1 = rng.choice([0.0, 1.2, 4.0])
    h2 = round(rng.uniform(8.0, 15.0), 3)
    z = [[0, 1, h0, 2], [2, 3, h1, 2], [4, 5, h2, 4]]
    return {"z": z, "color_threshold": ct,
            "above_threshold_color": above, "orientation": orientation}


def applies(p):
    z = p["z"] if "z" in p else _linkage_stdlib(p["x"], p.get("method", "single"))
    n = len(z) + 1
    ct = p.get("color_threshold")
    if ct is None:
        ct = 0.7 * max(row[2] for row in z)
    if ct <= 0:
        return False
    above = p.get("above_threshold_color", "C0")
    palette = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]
    color_idx = [0]
    hit = [False]

    def walk(node, below):
        if node < n:
            return
        a, b, h, _ = z[node - n]
        a, b = int(a), int(b)
        if h >= ct:
            for child in (a, b):
                if child >= n and z[child - n][2] < ct:
                    c = palette[color_idx[0] % len(palette)]
                    color_idx[0] += 1
                    if z[child - n][2] == 0.0 and c != above:
                        hit[0] = True
                    walk(child, True)
                else:
                    walk(child, False)
        else:
            if not below:
                color_idx[0] += 1
            walk(a, True)
            walk(b, True)

    walk(2 * n - 2, False)
    return hit[0]


def workaround(p):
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

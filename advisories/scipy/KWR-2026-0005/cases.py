"""scipy.spatial.distance.sokalmichener, directly or through cdist and pdist, drops the weights on mismatched positions.

Sokal-Michener distance is 2*(ntf + nft) / (ntt + nff + 2*(ntf + nft)), where the counts are weighted sums over the
positions. Before the fix, ntf and nft were counted without the weights, so the value is wrong whenever the weights
change the mismatch total while some weighted match remains.
"""


def cases():
    return [
        ("issue example", True, {"via": "direct", "dtype": "int", "u": [1, 0], "v": [1, 1], "w": [1.0, 0.2]}),
        ("three positions, one heavy mismatch", True,
         {"via": "direct", "dtype": "int", "u": [1, 1, 0], "v": [1, 0, 0], "w": [1.0, 5.0, 1.0]}),
        ("boolean arrays, unequal weights", True,
         {"via": "direct", "dtype": "bool", "u": [1, 0, 1, 0], "v": [1, 1, 0, 0], "w": [1.0, 2.0, 4.0, 3.0]}),
        ("uniform weights of 2 still change the mismatch total", True,
         {"via": "direct", "dtype": "int", "u": [1, 0, 1], "v": [1, 1, 0], "w": [2.0, 2.0, 2.0]}),
        ("cdist with metric='sokalmichener' and w", True,
         {"via": "cdist", "dtype": "int", "u": [[1, 0, 1, 0], [0, 0, 1, 1]], "v": [[1, 1, 0, 0], [1, 0, 1, 1]],
          "w": [1.0, 2.0, 4.0, 3.0]}),
        ("pdist with metric='sokalmichener' and w", True,
         {"via": "pdist", "dtype": "bool", "u": [[1, 0, 1, 0], [0, 0, 1, 1], [1, 1, 0, 0]], "v": None,
          "w": [1.0, 2.0, 4.0, 3.0]}),
        ("uniform weights of 1", False, {"via": "direct", "dtype": "int", "u": [1, 0], "v": [1, 1], "w": [1.0, 1.0]}),
        ("no weights given", False, {"via": "direct", "dtype": "int", "u": [1, 0, 1], "v": [1, 1, 0], "w": None}),
        ("identical vectors, weights irrelevant", False,
         {"via": "direct", "dtype": "int", "u": [1, 0, 1], "v": [1, 0, 1], "w": [1.0, 3.0, 7.0]}),
        ("no weighted match, both formulas saturate at 1", False,
         {"via": "direct", "dtype": "int", "u": [0, 0], "v": [1, 0], "w": [1.0, 0.2]}),
        ("cdist without weights", False,
         {"via": "cdist", "dtype": "int", "u": [[1, 0, 1, 0], [0, 0, 1, 1]], "v": [[1, 1, 0, 0], [1, 0, 1, 1]],
          "w": None}),
    ]


def _distance(u, v, w):
    # ntt = sum(u*v*w), nff = sum((1-u)*(1-v)*w), ntf = sum((1-u)*v*w), nft = sum(u*(1-v)*w)
    ntt = nff = mismatch = 0.0
    for ui, vi, wi in zip(u, v, w):
        if ui and vi:
            ntt += wi
        elif not ui and not vi:
            nff += wi
        else:
            mismatch += wi
    return 2.0 * mismatch / (ntt + nff + 2.0 * mismatch)


def expected(p):
    weight = p["w"] if p["w"] is not None else [1.0] * len(p["u"][0] if p["via"] != "direct" else p["u"])
    if p["via"] == "direct":
        return _distance(p["u"], p["v"], weight)
    if p["via"] == "cdist":
        return [[_distance(a, b, weight) for b in p["v"]] for a in p["u"]]
    rows = p["u"]
    return [_distance(rows[i], rows[j], weight) for i in range(len(rows)) for j in range(i + 1, len(rows))]


def observed(p):
    import numpy as np
    from scipy.spatial import distance

    def arr(x):
        return np.array(x, dtype={"bool": bool, "int": int, "float": float}[p["dtype"]])

    kw = {} if p["w"] is None else {"w": p["w"]}
    if p["via"] == "direct":
        return float(distance.sokalmichener(arr(p["u"]), arr(p["v"]), **kw))
    if p["via"] == "cdist":
        return distance.cdist(arr(p["u"]), arr(p["v"]), metric="sokalmichener", **kw).tolist()
    return distance.pdist(arr(p["u"]), metric="sokalmichener", **kw).tolist()

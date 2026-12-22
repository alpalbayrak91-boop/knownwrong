"""numpy.quantile misapplies weights when axis is a tuple of multiple axes."""


def cases():
    heavy_bottom = [[1.0, 1.0], [1e10, 1e10]]
    values = [[0.0, 0.0], [1.0, 1.0]]
    return [
        ("axis=(0,1), median dominated by bottom row", True,
         {"a": values, "w": heavy_bottom, "q": 0.5, "axis": (0, 1)}),
        ("axis=(1,0), median dominated by bottom row", True,
         {"a": values, "w": heavy_bottom, "q": 0.5, "axis": (1, 0)}),
        ("axis=(0,1), q=0.4 dominated by bottom row", True,
         {"a": values, "w": heavy_bottom, "q": 0.4, "axis": (0, 1)}),
        ("axis=None reduces values and weights consistently", False,
         {"a": values, "w": heavy_bottom, "q": 0.5, "axis": None}),
        ("single integer axis does not merge axes", False,
         {"a": values, "w": heavy_bottom, "q": 0.5, "axis": 0}),
        ("multiple axes with equal weights", False,
         {"a": values, "w": [[1.0, 1.0], [1.0, 1.0]],
          "q": 0.5, "axis": (0, 1)}),
    ]


def observed(p):
    import numpy as np
    result = np.quantile(
        np.asarray(p["a"], dtype=float),
        p["q"],
        axis=p["axis"],
        weights=np.asarray(p["w"], dtype=float),
        method="inverted_cdf",
    )
    # The axis=0 near miss has identical columns, so its first result suffices.
    return float(np.asarray(result).ravel()[0])


def expected(p):
    # The documented weighted "inverted_cdf" rule is to return "the smallest
    # value x such that the weighted cumulative distribution function is
    # greater than or equal to q". Thus sort values, accumulate their weights,
    # and select the first value whose normalized cumulative weight reaches q.
    if p["axis"] == 0:
        # Compute the first column, which observed() selects; both columns agree.
        pairs = [(row_a[0], row_w[0])
                 for row_a, row_w in zip(p["a"], p["w"])]
    else:
        # These cases reduce every element to one scalar.
        pairs = []
        for row_a, row_w in zip(p["a"], p["w"]):
            for value, weight in zip(row_a, row_w):
                pairs.append((value, weight))

    pairs.sort(key=lambda pair: pair[0])
    total = sum(weight for value, weight in pairs)
    cumulative = 0.0
    for value, weight in pairs:
        cumulative += weight
        if cumulative / total >= p["q"]:
            return float(value)
    return float(pairs[-1][0])

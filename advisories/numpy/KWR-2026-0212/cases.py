"""numpy.quantile and numpy.percentile misapply weights when axis is a tuple of
two or more axes in numpy 2.0.0 through 2.3.5 (PR #30070)."""


def cases():
    heavy_bottom = [[1.0, 1.0], [1e10, 1e10]]
    values = [[0.0, 0.0], [1.0, 1.0]]
    return [
        ("quantile axis=(0,1), median dominated by bottom row", True,
         {"fn": "quantile", "a": values, "w": heavy_bottom, "q": 0.5, "axis": (0, 1)}),
        ("percentile axis=(0,1), median dominated by bottom row", True,
         {"fn": "percentile", "a": values, "w": heavy_bottom, "q": 50.0, "axis": (0, 1)}),
        ("quantile axis=(1,0), median dominated by bottom row", True,
         {"fn": "quantile", "a": values, "w": heavy_bottom, "q": 0.5, "axis": (1, 0)}),
        ("quantile axis=None reduces values and weights consistently", False,
         {"fn": "quantile", "a": values, "w": heavy_bottom, "q": 0.5, "axis": None}),
        ("quantile single integer axis=0 does not merge axes", False,
         {"fn": "quantile", "a": values, "w": heavy_bottom, "q": 0.5, "axis": 0}),
        ("quantile multiple axes with equal weights", False,
         {"fn": "quantile", "a": values, "w": [[1.0, 1.0], [1.0, 1.0]], "q": 0.5, "axis": (0, 1)}),
    ]


def observed(p):
    import numpy as np

    fn = getattr(np, p["fn"])
    res = fn(
        np.asarray(p["a"], dtype=float),
        p["q"],
        axis=p["axis"],
        weights=np.asarray(p["w"], dtype=float),
        method="inverted_cdf",
    )
    return float(np.asarray(res).ravel()[0])


def expected(p):
    q = p["q"] / 100.0 if p["fn"] == "percentile" else p["q"]
    if p["axis"] == 0:
        pairs = [(row_a[0], row_w[0]) for row_a, row_w in zip(p["a"], p["w"])]
    elif p["axis"] == 1:
        pairs = list(zip(p["a"][0], p["w"][0]))
    else:
        pairs = [(v, w) for ra, rw in zip(p["a"], p["w"]) for v, w in zip(ra, rw)]
    pairs.sort(key=lambda pair: pair[0])
    total = sum(w for _, w in pairs)
    cum = 0.0
    for v, w in pairs:
        cum += w
        if cum / total >= q:
            return float(v)
    return float(pairs[-1][0])

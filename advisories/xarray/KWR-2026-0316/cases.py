"""Unsorted first MultiIndex level corrupts sparse=True conversion in xarray."""


def cases():
    return [
        ("da: reversed 3x3 sparse grid", True, {
            "api": "da",
            "sparse": True,
            "pairs": [
                [2, 2], [2, 1], [2, 0],
                [1, 2], [1, 1], [1, 0],
                [0, 2], [0, 1], [0, 0],
            ],
            "values": [256.0, 128.0, 64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0],
        }),
        ("ds: incomplete non-lexsorted sparse grid", True, {
            "api": "ds",
            "sparse": True,
            "pairs": [[1, 0], [0, 1], [2, 2], [0, 0]],
            "values": [10.0, 20.0, 40.0, 80.0],
        }),
        ("da: 3-level MultiIndex with level 0 unsorted", True, {
            "api": "da",
            "sparse": True,
            "pairs": [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]],
            "values": [1.0, 2.0, 4.0, 8.0],
        }),
        ("da: string levels with level 0 unsorted", True, {
            "api": "da",
            "sparse": True,
            "pairs": [["b", "x"], ["a", "y"], ["a", "x"], ["b", "y"]],
            "values": [1.0, 2.0, 4.0, 8.0],
        }),
        ("da: sorted sparse grid", False, {
            "api": "da",
            "sparse": True,
            "pairs": [[0, 0], [0, 1], [1, 0], [1, 1]],
            "values": [1.0, 2.0, 4.0, 8.0],
        }),
        ("da: swap within level 0 only (level 0 still non-decreasing)", False, {
            "api": "da",
            "sparse": True,
            "pairs": [[0, 1], [0, 0], [1, 0], [1, 1]],
            "values": [2.0, 1.0, 4.0, 8.0],
        }),
        ("ds: reversed grid with sparse=False", False, {
            "api": "ds",
            "sparse": False,
            "pairs": [[1, 1], [1, 0], [0, 1], [0, 0]],
            "values": [8.0, 4.0, 2.0, 1.0],
        }),
    ]


def expected(p):
    keys0 = sorted(set(pair[0] for pair in p["pairs"]))
    totals = dict((k, 0.0) for k in keys0)
    for pair, val in zip(p["pairs"], p["values"]):
        totals[pair[0]] += float(val)
    return [totals[k] for k in keys0]


def observed(p):
    import pandas as pd
    import xarray as xr

    pairs = [tuple(x) for x in p["pairs"]]
    n_levels = len(pairs[0])
    names = ["lev%d" % i for i in range(n_levels)]
    index = pd.MultiIndex.from_tuples(pairs, names=names)

    if p.get("api", "da") == "ds":
        frame = pd.DataFrame({"v": p["values"]}, index=index, dtype="float64")
        arr = xr.Dataset.from_dataframe(frame, sparse=p["sparse"])["v"]
    else:
        series = pd.Series(p["values"], index=index, dtype="float64")
        arr = xr.DataArray.from_series(series, sparse=p["sparse"])

    n0 = len(arr.coords[names[0]])
    totals = []
    for i in range(n0):
        value = arr.isel({names[0]: i}).sum().data
        if hasattr(value, "todense"):
            value = value.todense()
        if hasattr(value, "item"):
            value = value.item()
        totals.append(float(value))
    return totals

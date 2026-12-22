"""pandas groupby(as_index=False).std()/sem() corrupts numeric group labels.

The aggregated values need not be constant: std() takes the square root of
the grouping-key column as well as the aggregated variances, and sem() also
transforms that column. Using as_index=True avoids the corruption.
"""


def cases():
    constant = {"keys": [1, 1, 2, 2, 3, 3], "vals": [5, 5, 5, 5, 5, 5]}
    varying = {"keys": [1, 1, 2, 2, 3, 3], "vals": [1, 3, 2, 4, 5, 7]}
    return [
        ("std, constant values, as_index=False", True, dict(constant, op="std")),
        ("sem, constant values, as_index=False", True, dict(constant, op="sem")),
        ("std, varying values, as_index=False", True, dict(varying, op="std")),
        ("std, as_index=True", False, dict(constant, op="std", as_index=True)),
        ("sem, as_index=True", False, dict(constant, op="sem", as_index=True)),
        ("mean, as_index=False is unaffected", False, dict(constant, op="mean")),
    ]


def expected(p):
    # pandas documents as_index=False as: "For aggregated output, return
    # object with group labels as the columns." Each label must therefore be
    # the original key, unchanged. std and var use the sample formula with
    # ddof=1, sem is std / sqrt(n), and mean is the arithmetic group mean.
    groups = {}
    for key, value in zip(p["keys"], p["vals"]):
        groups.setdefault(key, []).append(value)

    out = []
    for key in sorted(groups):
        xs = groups[key]
        n = len(xs)
        mean = sum(xs) / n
        if p["op"] == "mean":
            agg = mean
        else:
            variance = sum((x - mean) ** 2 for x in xs) / (n - 1)
            std = variance ** 0.5
            agg = std if p["op"] == "std" else std / n ** 0.5
        out.append([float(key), agg])
    return out


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"a": p["keys"], "b": p["vals"]})
    as_index = p.get("as_index", False)
    result = getattr(df.groupby("a", as_index=as_index), p["op"])()
    if as_index:
        result = result.reset_index()
    return [
        [float(row[0]), float(row[1])]
        for row in result[["a", "b"]].values.tolist()
    ]

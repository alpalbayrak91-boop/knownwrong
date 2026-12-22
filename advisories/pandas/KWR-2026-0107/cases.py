"""pandas Series.groupby(categorical, dropna=False) drops the NaN group (GH#36327)."""
import math


def cases():
    return [
        ("sum, one NaN category", True,
         {"values": [1.0, 1.0, 1.0, 1.0], "cats": ["a", "b", "c", None], "agg": "sum", "dropna": False}),
        ("sum, two NaN rows", True,
         {"values": [2.0, 3.0, 5.0, 7.0, 11.0], "cats": ["a", "b", None, "a", None], "agg": "sum", "dropna": False}),
        ("count, NaN category", True,
         {"values": [1.0, 2.0, 3.0, 4.0], "cats": ["x", None, "x", None], "agg": "count", "dropna": False}),
        ("mean, NaN category", True,
         {"values": [1.0, 2.0, 3.0, 4.0], "cats": ["x", None, "x", None], "agg": "mean", "dropna": False}),
        ("sum, dropna=True keeps dropping NaN", False,
         {"values": [1.0, 1.0, 1.0, 1.0], "cats": ["a", "b", "c", None], "agg": "sum", "dropna": True}),
        ("sum, no NaN in categories", False,
         {"values": [1.0, 2.0, 3.0], "cats": ["a", "b", "a"], "agg": "sum", "dropna": False}),
        ("sum, object grouper with NaN", False,
         {"values": [1.0, 2.0, 3.0], "cats": ["a", None, "a"], "agg": "sum", "dropna": False, "as_object": True}),
    ]


def expected(p):
    # pandas documents dropna=False as "do not exclude NA/null values in the group keys",
    # so the NaN group must appear in the result alongside the observed categories.
    # Compute the aggregate per group with plain loops; NaN is its own group key.
    groups = {}
    for v, c in zip(p["values"], p["cats"]):
        if c is None and p["dropna"]:
            continue
        groups.setdefault(c, []).append(v)
    out = {}
    for key, vals in groups.items():
        if p["agg"] == "sum":
            out[key] = float(sum(vals))
        elif p["agg"] == "count":
            out[key] = float(len(vals))
        elif p["agg"] == "mean":
            out[key] = float(sum(vals)) / len(vals)
    return out


def observed(p):
    import pandas as pd
    values = pd.Series(p["values"])
    if p.get("as_object"):
        grouper = pd.Series(p["cats"], dtype=object)
    else:
        grouper = pd.Categorical(p["cats"])
    res = getattr(values.groupby(grouper, dropna=p["dropna"]), p["agg"])()
    # Map the index to plain Python keys; NaN keys become None so they compare with expected().
    return {None if pd.isna(k) else k: float(v) for k, v in res.items()}
